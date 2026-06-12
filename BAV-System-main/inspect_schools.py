import sys
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
from app.database.db import get_db
from app.database.models import School

engine = create_engine("sqlite:///shikshasgaurd.db")
Session = sessionmaker(bind=engine)
session = Session()

pseudocodes = [3794856, 5808113, 6656506, 4277569, 5915876, 5082527, 7824603, 8480129]
schools = session.query(School).filter(School.pseudocode.in_(pseudocodes)).all()

print(f"{'Pseudocode':<12} | {'Level':<15} | {'Risk Score':<10} | {'Risk Level':<10} | {'Students':<8} | {'Teachers':<8} | {'Classrooms':<10}")
print("-" * 90)
for s in schools:
    print(f"{s.pseudocode:<12} | {s.school_level:<15} | {s.risk_score:<10} | {s.risk_level:<10} | {s.total_students:<8} | {s.total_tch:<8} | {s.classrooms_total:<10}")
