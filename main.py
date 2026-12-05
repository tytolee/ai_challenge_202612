import os
import uuid
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from lunch_agent.graph import build_lunch_graph
from lunch_agent.history_store import HistoryStore
from lunch_agent.state import LunchAgentState, MenuItem

load_dotenv(override=True)

EXCLUDE_DAYS = 5  # 최근 5일 이내 확정된 메뉴 중복 추천 방지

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


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        print("[주의] OPENAI_API_KEY가 설정되지 않았습니다.")
        return

    app = build_lunch_graph()
    store = HistoryStore("data/history.json")
    session_id = str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": session_id}}

    print(f"=== 점심 메뉴 결정 에이전트 (세션: {session_id}) ===")
    print(f"최근 {EXCLUDE_DAYS}일 이내 확정된 메뉴는 자동으로 제외됩니다. (종료: 'q')\n")

    while True:
        recent_menus = store.get_recent_menus(within_days=EXCLUDE_DAYS)
        if recent_menus:
            print(f"[제외 중인 최근 {EXCLUDE_DAYS}일 메뉴] {', '.join(recent_menus)}")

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
            "exclude_days": EXCLUDE_DAYS,
            "recent_menus": recent_menus,
            "menu_catalog": SAMPLE_MENUS,
            "user_feedback": "",
        }

        result = app.invoke(current_state, config=config)

        # 입력 보완 루프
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
            result = app.invoke(current_state, config=config)

        # 추천 결과 확인 및 승인/수정 루프
        while True:
            response_text = result.get("response_text") or ""
            store.append_message(session_id, "assistant", response_text)

            print("\n=== 추천 결과 ===")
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
                    print(f"\n[저장 완료] '{chosen['name']}'이(가) 기록되어 향후 {EXCLUDE_DAYS}일간 제외됩니다.\n")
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
            result = app.invoke(revised_state, config=config)
            if not result.get("is_valid_input"):
                msg = result.get("validation_message") or ""
                store.append_message(session_id, "assistant", msg)
                print(f"\n[확인 필요] {msg}")
                break


if __name__ == "__main__":
    main()