import os
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from .state import LunchAgentState, MenuItem


DEFAULT_EXCLUDE_DAYS = 5


class ParsedLunchConditions(BaseModel):
    """사용자 자연어 입력에서 추출할 점심 조건 스키마"""

    is_lunch_related: bool = Field(
        default=True,
        description="점심 메뉴 추천과 관련된 요청인지 여부",
    )
    categories: list[str] = Field(
        default_factory=list,
        description="원하는 음식 카테고리 목록 (예: 한식, 중식, 양식, 일식)",
    )
    budget: int | None = Field(
        default=None,
        description="1인당 예산 한도 원 단위 정수 (예: 8,000원 -> 8000)",
    )
    excluded_tags: list[str] = Field(
        default_factory=list,
        description="피하고 싶은 특성/태그 목록 (예: 매운 음식 -> '매움')",
    )
    exclude_days: int | None = Field(
        default=None,
        description=(
            "최근 며칠 이내 먹은 메뉴를 제외할지 나타내는 양의 정수 "
            "(예: '최근 3일 내 먹은 메뉴 제외' -> 3, '일주일 내 메뉴 제외' -> 7; 언급 없으면 None)"
        ),
    )
    missing_info_message: str = Field(
        default="",
        description="예산이나 핵심 조건이 부족할 때 사용자에게 되물을 안내 문구",
    )


def _get_llm(temperature: float = 0.2) -> ChatOpenAI | None:
    """환경변수 기준으로 ChatOpenAI 인스턴스를 반환합니다."""
    if not os.getenv("OPENAI_API_KEY"):
        return None
    model_name = os.getenv("LUNCH_AGENT_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model_name, temperature=temperature)


def validate_input(state: LunchAgentState) -> LunchAgentState:
    """사용자 입력을 LLM으로 파싱하고 점심 추천 조건의 충분성을 검증합니다."""
    user_input = (state.get("user_input") or "").strip()
    current_exclude_days = state.get("exclude_days") or DEFAULT_EXCLUDE_DAYS

    if not user_input:
        return {
            "exclude_days": current_exclude_days,
            "is_valid_input": False,
            "validation_message": "점심 메뉴 조건(카테고리, 예산, 피하고 싶은 음식 등)을 입력해 주세요.",
        }

    llm = _get_llm(temperature=0.0)

    if llm is not None:
        structured_llm = llm.with_structured_output(ParsedLunchConditions)
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "당신은 팀 점심 메뉴 추천 에이전트의 입력 분석기입니다. "
                    "사용자 문장에서 원하는 카테고리, 예산(숫자 원 단위), 제외할 태그('매움' 등), "
                    "최근 며칠 이내 메뉴를 제외할지(exclude_days, 예: '최근 3일' -> 3, '일주일' -> 7)를 추출하세요. "
                    "제외 일수 언급이 없으면 exclude_days는 null로 두세요. "
                    "점심 식사와 무관한 입력이면 is_lunch_related=False로 두고 안내 메시지를 작성하세요. "
                    "예산이 명시되지 않았다면 missing_info_message에 예산을 물어보세요.",
                ),
                ("human", "{user_input}"),
            ]
        )
        parsed: ParsedLunchConditions = (prompt | structured_llm).invoke(
            {"user_input": user_input}
        )

        if not parsed.is_lunch_related:
            return {
                "exclude_days": current_exclude_days,
                "is_valid_input": False,
                "validation_message": parsed.missing_info_message
                or "점심 메뉴 추천과 관련된 조건(카테고리, 예산, 기피 메뉴 등)을 입력해 주세요.",
            }

        categories = state.get("categories") or parsed.categories
        budget = state.get("budget") if state.get("budget") is not None else parsed.budget
        excluded_tags = state.get("excluded_tags") or parsed.excluded_tags

        # 자연어에서 exclude_days가 추출된 경우 우선 반영, 없으면 기존/기본값 유지
        resolved_exclude_days = (
            parsed.exclude_days
            if parsed.exclude_days is not None and parsed.exclude_days > 0
            else current_exclude_days
        )

        if budget is None:
            return {
                "categories": categories,
                "budget": None,
                "excluded_tags": excluded_tags,
                "exclude_days": resolved_exclude_days,
                "is_valid_input": False,
                "validation_message": parsed.missing_info_message
                or "예산 한도(예: 8,000원)를 알려주시면 조건에 맞는 메뉴를 골라드릴게요.",
            }

        return {
            "categories": categories,
            "budget": budget,
            "excluded_tags": excluded_tags,
            "exclude_days": resolved_exclude_days,
            "is_valid_input": True,
            "validation_message": "",
        }

    budget = state.get("budget")
    if budget is None:
        return {
            "exclude_days": current_exclude_days,
            "is_valid_input": False,
            "validation_message": "예산 한도(예: 8,000원)를 함께 알려주시면 더 정확히 추천할 수 있어요.",
        }

    return {
        "exclude_days": current_exclude_days,
        "is_valid_input": True,
        "validation_message": "",
    }


def filter_candidates(state: LunchAgentState) -> LunchAgentState:
    """예산, 기피 태그, 최근 N일 주문 이력을 기준으로 후보 메뉴를 1차 필터링합니다."""
    catalog: list[MenuItem] = state.get("menu_catalog") or []
    categories = set(state.get("categories") or [])
    budget = state.get("budget")
    excluded_tags = {tag.strip() for tag in (state.get("excluded_tags") or [])}
    recent_menus = set(state.get("recent_menus") or [])

    filtered: list[MenuItem] = []
    for menu in catalog:
        if categories and menu["category"] not in categories:
            continue
        if budget is not None and menu["price"] > budget:
            continue
        if excluded_tags and (excluded_tags & set(menu.get("tags") or [])):
            continue
        if menu["name"] in recent_menus:
            continue
        filtered.append(menu)

    return {
        "candidate_menus": filtered,
    }


def rank_menus(state: LunchAgentState) -> LunchAgentState:
    """필터링된 후보군에서 선호도를 반영해 최적 메뉴를 고르고 추천 사유를 생성합니다."""
    candidates: list[MenuItem] = state.get("candidate_menus") or []
    exclude_days = state.get("exclude_days") or DEFAULT_EXCLUDE_DAYS

    if not candidates:
        return {
            "recommended_menu": None,
            "alternative_menus": [],
            "recommendation_reason": (
                f"최근 {exclude_days}일 제외 및 예산·선호 조건에 맞는 메뉴가 없습니다. "
                "제외 일수나 예산/카테고리 조건을 완화해 다시 시도해 주세요."
            ),
        }

    sorted_candidates = sorted(
        candidates,
        key=lambda item: item.get("preference_score", 0.0),
        reverse=True,
    )

    recommended = sorted_candidates[0]
    alternatives = sorted_candidates[1:3]

    default_reason = (
        f"예산 {state.get('budget'):,}원 이하 조건을 충족하고 최근 {exclude_days}일 주문 내역과 겹치지 않으며, "
        f"선호도 점수({recommended.get('preference_score', 0.0):.0%})가 가장 높습니다."
        if isinstance(state.get("budget"), int)
        else f"최근 {exclude_days}일 주문 내역과 겹치지 않으며 선호도 점수({recommended.get('preference_score', 0.0):.0%})가 가장 높습니다."
    )

    llm = _get_llm(temperature=0.4)
    if llm is not None:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "당신은 점심 메뉴 추천의 근거를 간결하고 설득력 있게 작성하는 도우미입니다. "
                    "제공된 예산, 제외 조건, 제외 기준 일수(exclude_days), 최근 주문 메뉴, 선호도 점수를 바탕으로 "
                    "왜 이 메뉴가 가장 적합한지 1~2문장으로 요약하세요. 없는 수치는 지어내지 마세요.",
                ),
                (
                    "human",
                    "추천 메뉴: {recommended}\n"
                    "예산: {budget}\n"
                    "제외 태그: {excluded_tags}\n"
                    "중복 제외 기준 일수: 최근 {exclude_days}일\n"
                    "제외된 최근 주문 메뉴: {recent_menus}",
                ),
            ]
        )
        chain = prompt | llm
        ai_msg = chain.invoke(
            {
                "recommended": recommended,
                "budget": state.get("budget"),
                "excluded_tags": state.get("excluded_tags") or [],
                "exclude_days": exclude_days,
                "recent_menus": state.get("recent_menus") or [],
            }
        )
        reason = (ai_msg.content or "").strip() or default_reason
    else:
        reason = default_reason

    return {
        "recommended_menu": recommended,
        "alternative_menus": alternatives,
        "recommendation_reason": reason,
    }


def generate_response(state: LunchAgentState) -> LunchAgentState:
    """추천 메뉴와 대안, 판단 근거를 사람이 읽기 쉬운 형태로 정리합니다."""
    recommended = state.get("recommended_menu")
    alternatives = state.get("alternative_menus") or []
    reason = state.get("recommendation_reason") or ""

    if not recommended:
        return {
            "response_text": reason or "추천할 메뉴를 찾지 못했습니다.",
            "approval_status": "pending",
        }

    alt_names = ", ".join(f"{item['name']}({item['category']})" for item in alternatives)
    alt_line = f"\n대안 메뉴: {alt_names}" if alt_names else ""

    response_text = (
        f"오늘 점심 추천 메뉴는 **{recommended['name']} ({recommended['category']}, {recommended['price']:,}원)**입니다.\n"
        f"추천 이유: {reason}{alt_line}\n"
        f"이 메뉴로 진행할까요? (승인 / 수정 요청)"
    )

    return {
        "response_text": response_text,
        "approval_status": "pending",
    }


def human_approval(state: LunchAgentState) -> LunchAgentState:
    """사용자의 승인 여부 또는 수정 피드백을 반영합니다."""
    feedback = (state.get("user_feedback") or "").strip()

    if feedback in {"승인", "ok", "OK", "좋아요", "확정"}:
        return {"approval_status": "approved"}

    if feedback:
        return {"approval_status": "rejected"}

    return {"approval_status": "pending"}


def finalize_announcement(state: LunchAgentState) -> LunchAgentState:
    """승인된 메뉴를 기준으로 팀원 공지용 문구를 생성합니다."""
    recommended = state.get("recommended_menu")
    if not recommended:
        return {
            "announcement_text": "확정된 메뉴가 없습니다.",
        }

    announcement: dict[str, Any] | str = (
        f"[오늘 점심 메뉴 공지]\n"
        f"오늘 점심은 **{recommended['name']}** ({recommended['category']}, {recommended['price']:,}원)으로 결정되었습니다!"
    )

    return {
        "announcement_text": announcement,
    }