import os
import uuid
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from lunch_agent.graph import build_lunch_graph
from lunch_agent.history_store import HistoryStore
from lunch_agent.nodes import DEFAULT_EXCLUDE_DAYS
from lunch_agent.state import LunchAgentState, MenuItem

load_dotenv(override=True)

SAMPLE_MENUS: list[MenuItem] = [
    {"name": "된장찌개", "category": "한식", "price": 8000, "tags": ["안매움", "국물"], "preference_score": 0.70},
    {"name": "제육볶음", "category": "한식", "price": 8000, "tags": ["매움", "고기"], "preference_score": 0.85},
    {"name": "치즈버거", "category": "양식", "price": 7800, "tags": ["안매움", "간편식"], "preference_score": 0.65},
    {"name": "짜장면", "category": "중식", "price": 7000, "tags": ["안매움", "면"], "preference_score": 0.60},
    {"name": "순두부찌개", "category": "한식", "price": 8000, "tags": ["매움", "국물"], "preference_score": 0.75},
]


def _prompt_user(message: str) -> str:
    try:
        return input(message).strip()
    except (EOFError, KeyboardInterrupt):
        return "종료"


def _run_from_validation(app, store: HistoryStore, state: LunchAgentState, config: dict) -> LunchAgentState:
    """입력 검증을 수행한 뒤, 파싱된 exclude_days 기준으로 최근 메뉴를 불러와 추천을 이어갑니다."""
    # 1단계: validate_input까지 진행 (예산 누락 시 invalid_end로 종료)
    validated = app.invoke(state, config=config)
    if not validated.get("is_valid_input"):
        return validated

    # 2단계: 자연어에서 추출된 exclude_days 기준으로 최근 주문 메뉴 조회 및 반영
    days = validated.get("exclude_days") or DEFAULT_EXCLUDE_DAYS
    dynamic_recent_menus = store.get_recent_menus(within_days=days)

    prepared_state: LunchAgentState = {
        **validated,
        "exclude_days": days,
        "recent_menus": dynamic_recent_menus,
    }

    # 체크포인트 상태를 갱신한 뒤 filter_candidates부터 실행
    app.update_state(config, prepared_state)
    return app.invoke(None, config=config, as_node="validate_input")


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        print("[주의] OPENAI_API_KEY가 설정되지 않았습니다.")
        return

    app = build_lunch_graph()
    store = HistoryStore("data/history.json")
    session_id = str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": session_id}}

    print(f"=== 점심 메뉴 결정 에이전트 (세션: {session_id}) ===")
    print(f"기본 중복 제외 기준은 {DEFAULT_EXCLUDE_DAYS}일이며, '최근 3일 내 먹은 메뉴는 제외해 줘'처럼 일수를 지정할 수 있습니다. (종료: 'q')\n")

    while True:
        user_query = _prompt_user("점심 조건 입력 > ")
        if user_query.lower() in {"종료", "quit", "q", "exit"}:
            print("에이전트를 종료합니다.")
            break
        if not user_query:
            continue

        store.append_message(session_id, "user", user_query)

        current_state: LunchAgentState = {
            "messages": [HumanMessage(content=user_query)],
            "user_input": user_query,
            "categories": [],
            "budget": None,
            "excluded_tags": [],
            "exclude_days": DEFAULT_EXCLUDE_DAYS,
            "recent_menus": [],
            "menu_catalog": SAMPLE_MENUS,
            "user_feedback": "",
        }

        result = _run_from_validation(app, store, current_state, config)

        while not result.get("is_valid_input"):
            msg = result.get("validation_message") or "조건을 보완해 주세요."
            store.append_message(session_id, "assistant", msg)
            print(f"\n[입력 보완 필요] {msg}")

            supplement = _prompt_user("추가 입력 (종료: 'q') > ")
            if supplement.lower() in {"종료", "quit", "q", "exit"}:
                print("에이전트를 종료합니다.")
                return

            store.append_message(session_id, "user", supplement)
            merged_query = f"{current_state['user_input']} {supplement}".strip()
            current_state = {
                **current_state,
                "messages": [HumanMessage(content=supplement)],
                "user_input": merged_query,
                "categories": [],
                "budget": None,
                "excluded_tags": [],
            }
            result = _run_from_validation(app, store, current_state, config)

        while True:
            days = result.get("exclude_days") or DEFAULT_EXCLUDE_DAYS
            excluded_list = result.get("recent_menus") or []
            print(f"\n[적용된 중복 제외 기준: 최근 {days}일 | 제외 메뉴: {', '.join(excluded_list) if excluded_list else '없음'}]")

            response_text = result.get("response_text") or ""
            store.append_message(session_id, "assistant", response_text)

            print("=== 추천 결과 ===")
            print(response_text)
            print()

            feedback = _prompt_user("응답 ('승인' 또는 수정 요청, 종료: 'q') > ")
            if feedback.lower() in {"종료", "quit", "q", "exit"}:
                print("에이전트를 종료합니다.")
                return
            if not feedback:
                continue

            store.append_message(session_id, "user", feedback)

            if feedback in {"승인", "ok", "OK", "좋아요", "확정"}:
                approved_state: LunchAgentState = {
                    **result,
                    "messages": [HumanMessage(content=feedback)],
                    "user_feedback": feedback,
                }
                final_result = app.invoke(approved_state, config=config)
                announcement = final_result.get("announcement_text") or ""
                store.append_message(session_id, "assistant", announcement)

                print("\n=== 최종 공지문 ===")
                print(announcement)

                chosen = final_result.get("recommended_menu")
                if chosen:
                    store.record_confirmed_menu(
                        menu_name=chosen["name"],
                        category=chosen["category"],
                        price=chosen["price"],
                    )
                    print(f"\n[저장 완료] '{chosen['name']}' 메뉴가 이력에 기록되었습니다.\n")
                break

            revised_input = f"{result.get('user_input', '')}. 수정 요청: {feedback}".strip()
            revised_state: LunchAgentState = {
                **result,
                "messages": [HumanMessage(content=feedback)],
                "user_input": revised_input,
                "categories": [],
                "budget": None,
                "excluded_tags": [],
                "user_feedback": "",
            }
            result = _run_from_validation(app, store, revised_state, config)
            if not result.get("is_valid_input"):
                msg = result.get("validation_message") or ""
                store.append_message(session_id, "assistant", msg)
                print(f"\n[확인 필요] {msg}")
                break


if __name__ == "__main__":
    main()