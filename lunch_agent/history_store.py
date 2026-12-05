import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


class HistoryStore:
    """대화 기록과 날짜별 확정 메뉴 이력을 JSON 파일로 관리합니다."""

    def __init__(self, file_path: str | Path = "data/history.json") -> None:
        self.file_path = Path(file_path)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.file_path.exists():
            self._save({"conversations": [], "menu_history": []})

    def _load(self) -> dict[str, Any]:
        with self.file_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: dict[str, Any]) -> None:
        with self.file_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def append_message(self, session_id: str, role: str, content: str) -> None:
        """사용자와 에이전트 간의 대화 턴을 저장합니다."""
        data = self._load()
        data["conversations"].append(
            {
                "session_id": session_id,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "role": role,
                "content": content,
            }
        )
        self._save(data)

    def record_confirmed_menu(self, menu_name: str, category: str, price: int) -> None:
        """승인된 점심 메뉴와 확정 일시를 기록합니다."""
        data = self._load()
        data["menu_history"].append(
            {
                "date": datetime.now().strftime("%Y-%m-%d"),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "menu_name": menu_name,
                "category": category,
                "price": price,
            }
        )
        self._save(data)

    def get_recent_menus(self, within_days: int = 5) -> list[str]:
        """최근 within_days일 이내에 확정된 메뉴 이름 목록을 중복 없이 반환합니다."""
        data = self._load()
        cutoff = datetime.now() - timedelta(days=within_days)
        recent: list[str] = []

        for entry in data.get("menu_history", []):
            raw_ts = entry.get("timestamp") or f"{entry.get('date')}T00:00:00"
            try:
                recorded_at = datetime.fromisoformat(raw_ts)
            except ValueError:
                continue

            if recorded_at >= cutoff:
                name = entry.get("menu_name")
                if name and name not in recent:
                    recent.append(name)

        return recent