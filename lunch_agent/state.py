from typing import Annotated, Any, Literal, TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage


class MenuItem(TypedDict):
    name: str
    category: str
    price: int
    tags: list[str]
    preference_score: float


class LunchAgentState(TypedDict, total=False):
    # 대화 이력 (LangGraph 메시지 누적)
    messages: Annotated[list[AnyMessage], add_messages]

    # 1. 입력 및 파싱된 조건
    user_input: str
    categories: list[str]
    budget: int | None
    excluded_tags: list[str]
    exclude_days: int
    recent_menus: list[str]
    menu_catalog: list[MenuItem]

    # 2. 입력 검증 결과
    is_valid_input: bool
    validation_message: str

    # 3. 필터링 및 추천 결과
    candidate_menus: list[MenuItem]
    recommended_menu: MenuItem | None
    alternative_menus: list[MenuItem]
    recommendation_reason: str
    response_text: str

    # 4. 사용자 확인 및 확정 공지
    approval_status: Literal["pending", "approved", "rejected"]
    user_feedback: str
    announcement_text: str
    debug_info: dict[str, Any]