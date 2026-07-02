"""One-time: load the hardcoded SKILL_ONTOLOGY + SKILL_ALIASES into the DB.

After this, the DB (skill_ontology / skill_alias) is the source of truth and the
learning loop grows it. Idempotent — safe to re-run.

    DATABASE_URL=postgresql://postgres:postgres@localhost:5432/cv_assistant \
    PYTHONPATH=. python scripts/seed_ontology_db.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from sqlalchemy.dialects.postgresql import insert as pg_insert

from services.ontology import SKILL_ONTOLOGY, SKILL_ALIASES
from shared.db_session import engine, SessionLocal
from models.database import Base, SkillOntologyDB, SkillAliasDB


def main() -> None:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    n_skill = n_alias = 0
    try:
        for category, subcats in SKILL_ONTOLOGY.items():
            for _sub, skills in subcats.items():
                for sk in skills:
                    r = db.execute(
                        pg_insert(SkillOntologyDB).values(
                            canonical=sk, skill_type="tech", category=category,
                            status="seed", source="seed", version_added=1,
                        ).on_conflict_do_nothing(index_elements=["canonical"])
                    )
                    n_skill += r.rowcount or 0
                    a = db.execute(
                        pg_insert(SkillAliasDB).values(
                            alias=sk.lower(), canonical=sk, lang="en", status="seed",
                        ).on_conflict_do_nothing(index_elements=["alias", "canonical"])
                    )
                    n_alias += a.rowcount or 0
        for alias, canon in SKILL_ALIASES.items():
            a = db.execute(
                pg_insert(SkillAliasDB).values(
                    alias=alias.lower(), canonical=canon, lang="en", status="seed",
                ).on_conflict_do_nothing(index_elements=["alias", "canonical"])
            )
            n_alias += a.rowcount or 0
        db.commit()
        print(f"Seeded +{n_skill} skills, +{n_alias} aliases")
        print("ontology rows:", db.query(SkillOntologyDB).count(),
              "| alias rows:", db.query(SkillAliasDB).count())
    finally:
        db.close()


if __name__ == "__main__":
    main()
