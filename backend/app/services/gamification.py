from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from sqlalchemy.orm import Session

from app.models import (
    Badge,
    DoseLog,
    Medication,
    Mission,
    User,
    UserArticleRead,
    UserBadge,
    UserMission,
)
from app.schemas import BadgeOut, FlameStateOut, MissionOut

POINTS_YOLO = 20
POINTS_MANUAL = 10
POINTS_MISSION = 15
POINTS_ARTICLE = 10


def compute_flame_status(user: User, today_str: str | None = None) -> FlameStateOut:
    """Compute TikTok-style 3-state Flame Streak from PRD section 7.3."""
    today = date.fromisoformat(today_str) if today_str else date.today()
    today_iso = today.isoformat()
    yesterday_iso = (today - timedelta(days=1)).isoformat()

    # Check streak break: missed an entire calendar day (last_completed_date older than yesterday)
    if user.streak_days > 0 and user.last_completed_date:
        if user.last_completed_date not in (today_iso, yesterday_iso):
            user.streak_days = 0

    days = max(0, user.streak_days)
    if days < 3:
        progress_day = max(1, days) if user.last_dose_date_today == today_iso or days > 0 else 0
        return FlameStateOut(
            status="NO_FLAME",
            streak_days=days,
            progress_day=progress_day,
            label=f"Hari ke-{max(1, days)} dari 3",
            message=f"Hari ke-{max(1, days)} dari 3 untuk menyalakan api streak",
        )

    if user.last_dose_date_today != today_iso:
        return FlameStateOut(
            status="GRAY_PENDING",
            streak_days=days,
            progress_day=days,
            label=f"Api Padam Sementara · {days} Hari",
            message="Minum obat hari ini agar api menyala kembali",
        )

    return FlameStateOut(
        status="LIT",
        streak_days=days,
        progress_day=days,
        label=f"Api Nyala · {days} Hari",
        message="Api streak menyala! Pertahankan konsistensimu hari ini.",
    )


def ensure_today_missions(db: Session, user_id: int, today_str: str | None = None) -> list[MissionOut]:
    day_str = today_str or date.today().isoformat()
    missions = db.query(Mission).order_by(Mission.id.asc()).all()
    existing = {
        um.mission_id: um
        for um in db.query(UserMission)
        .filter(UserMission.user_id == user_id, UserMission.mission_date == day_str)
        .all()
    }
    created = False
    for m in missions:
        if m.id not in existing:
            um = UserMission(
                user_id=user_id,
                mission_id=m.id,
                mission_date=day_str,
                progress_count=0,
                is_completed=False,
            )
            db.add(um)
            existing[m.id] = um
            created = True
    if created:
        db.commit()
        for um in existing.values():
            db.refresh(um)

    return [
        MissionOut(
            id=m.id,
            code=m.code,
            title=m.title,
            description=m.description,
            target_count=m.target_count,
            progress_count=existing[m.id].progress_count,
            is_completed=existing[m.id].is_completed,
            points_reward=m.points_reward,
        )
        for m in missions
    ]


def _complete_mission_by_code(
    db: Session, user: User, mission_code: str, day_str: str
) -> int:
    ensure_today_missions(db, user.id, day_str)
    mission = db.query(Mission).filter(Mission.code == mission_code).first()
    if not mission:
        return 0
    um = (
        db.query(UserMission)
        .filter(
            UserMission.user_id == user.id,
            UserMission.mission_id == mission.id,
            UserMission.mission_date == day_str,
        )
        .first()
    )
    if not um or um.is_completed:
        return 0
    um.progress_count = min(mission.target_count, um.progress_count + 1)
    if um.progress_count >= mission.target_count:
        um.is_completed = True
        user.points += mission.points_reward
        return mission.points_reward
    return 0


def evaluate_badges(db: Session, user: User) -> list[str]:
    badges = db.query(Badge).all()
    unlocked_ids = {
        ub.badge_id
        for ub in db.query(UserBadge).filter(UserBadge.user_id == user.id).all()
    }
    completed_doses = (
        db.query(DoseLog)
        .filter(
            DoseLog.patient_id == user.id,
            DoseLog.status.in_(["VERIFIED_YOLO", "CONFIRMED_MANUAL"]),
        )
        .count()
    )
    yolo_verified_count = (
        db.query(DoseLog)
        .filter(DoseLog.patient_id == user.id, DoseLog.status == "VERIFIED_YOLO")
        .count()
    )
    articles_read = (
        db.query(UserArticleRead).filter(UserArticleRead.user_id == user.id).count()
    )

    conditions = {
        "FIRST_STEP": completed_doses >= 1,
        "FIRST_FLAME": user.streak_days >= 3,
        "ACCURATE_DETECTION": yolo_verified_count >= 3,
        "THERAPY_WISE": articles_read >= 3,
        "ROUTINE_GUARDIAN": user.streak_days >= 7,
    }

    newly_unlocked: list[str] = []
    for badge in badges:
        if badge.id not in unlocked_ids and conditions.get(badge.code, False):
            db.add(UserBadge(user_id=user.id, badge_id=badge.id))
            newly_unlocked.append(badge.title)
    return newly_unlocked


def record_dose_completion(
    db: Session,
    user: User,
    dose_log: DoseLog,
    med: Medication,
    method: str,  # "YOLO" | "MANUAL"
    delay_minutes: int = 0,
    day_str: str | None = None,
) -> tuple[int, list[str]]:
    """Update points, streak, daily missions, and badges on dose completion."""
    today_iso = day_str or dose_log.scheduled_for_date or date.today().isoformat()
    compute_flame_status(user, today_iso)  # applies break check if expired

    earned = POINTS_YOLO if method == "YOLO" else POINTS_MANUAL
    user.points += earned
    user.last_dose_date_today = today_iso

    # Check if all active doses for today are now completed
    active_meds_count = (
        db.query(Medication)
        .filter(Medication.patient_id == user.id, Medication.is_active.is_(True))
        .count()
    )
    completed_today_count = (
        db.query(DoseLog)
        .filter(
            DoseLog.patient_id == user.id,
            DoseLog.scheduled_for_date == today_iso,
            DoseLog.status.in_(["VERIFIED_YOLO", "CONFIRMED_MANUAL"]),
        )
        .count()
    )
    if active_meds_count > 0 and completed_today_count >= active_meds_count:
        if user.last_completed_date != today_iso:
            user.streak_days += 1
            user.last_completed_date = today_iso
    elif user.streak_days == 0:
        # First completed dose ever starts day 1 progress
        user.streak_days = 1
        user.last_completed_date = today_iso

    # Missions
    if med.slot_label == "Pagi" and (delay_minutes is None or delay_minutes <= 15):
        earned += _complete_mission_by_code(db, user, "MORNING_ON_TIME", today_iso)
    if method == "YOLO":
        earned += _complete_mission_by_code(db, user, "CAMERA_VERIFY_1", today_iso)

    db.flush()
    unlocked = evaluate_badges(db, user)
    return earned, unlocked


def record_education_read(
    db: Session, user: User, article_id: int, today_str: str | None = None
) -> int:
    today_iso = today_str or date.today().isoformat()
    already_read = (
        db.query(UserArticleRead)
        .filter(UserArticleRead.user_id == user.id, UserArticleRead.article_id == article_id)
        .first()
    )
    today_reads = (
        db.query(UserArticleRead)
        .filter(UserArticleRead.user_id == user.id)
        .all()
    )
    rewarded_today = any(
        r.read_at.astimezone(timezone.utc).date().isoformat() == today_iso
        for r in today_reads
    )

    if not already_read:
        db.add(UserArticleRead(user_id=user.id, article_id=article_id))

    earned = 0
    if not rewarded_today:
        user.points += POINTS_ARTICLE
        earned += POINTS_ARTICLE

    earned += _complete_mission_by_code(db, user, "READ_EDU_1", today_iso)
    db.flush()
    evaluate_badges(db, user)
    return earned


def get_badges_for_user(db: Session, user_id: int) -> list[BadgeOut]:
    badges = db.query(Badge).order_by(Badge.id.asc()).all()
    user_badges = {
        ub.badge_id: ub
        for ub in db.query(UserBadge).filter(UserBadge.user_id == user_id).all()
    }
    return [
        BadgeOut(
            id=b.id,
            code=b.code,
            title=b.title,
            criteria_description=b.criteria_description,
            unlocked=b.id in user_badges,
            unlocked_at=user_badges[b.id].unlocked_at if b.id in user_badges else None,
        )
        for b in badges
    ]
