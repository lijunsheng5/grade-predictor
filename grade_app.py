# 학생 최종 성적 예측 프로그램 (CLI)
# grade_model.py 가 만든 grade_model.joblib 을 불러와서 쓴다.
# 실행: python grade_app.py

import joblib
import pandas as pd

model = joblib.load("grade_model.joblib")


def ask_int(text, low, high):
    """low~high 사이의 정수를 입력받는다. 잘못 입력하면 다시 묻는다."""
    while True:
        value = input(text)
        if value.isdigit() and low <= int(value) <= high:
            return int(value)
        print(f"  {low}~{high} 사이의 숫자를 입력하세요.")


def get_student():
    """학생 정보를 입력받아 딕셔너리로 돌려준다."""
    print("\n[학생 정보 입력]")
    student = {}
    student["age"] = ask_int("나이 (15~22): ", 15, 22)
    student["studytime"] = ask_int("주당 공부 시간 (1: 2시간 미만, 2: 2~5시간, 3: 5~10시간, 4: 10시간 이상): ", 1, 4)
    student["failures"] = ask_int("과거 낙제 횟수 (0~3): ", 0, 3)
    student["absences"] = ask_int("결석 횟수 (0~75): ", 0, 75)
    student["goout"] = ask_int("친구와 노는 빈도 (1: 매우 적음 ~ 5: 매우 많음): ", 1, 5)
    student["higher"] = ask_int("대학 진학 희망 (1: 예, 0: 아니오): ", 0, 1)
    student["G1"] = ask_int("1차 성적 (0~20): ", 0, 20)
    student["G2"] = ask_int("2차 성적 (0~20): ", 0, 20)
    return student


def predict_score(student):
    """학생 정보로 최종 성적을 예측한다. 0~20 범위로 맞춘다."""
    data = pd.DataFrame([student])
    score = model.predict(data)[0]
    return max(0, min(20, score))


def get_grade(score):
    if score >= 16:
        return "A"
    elif score >= 14:
        return "B"
    elif score >= 12:
        return "C"
    elif score >= 10:
        return "D"
    else:
        return "F"


def feature_a(student):
    """기능 A: 예상 최종 성적 계산"""
    score = predict_score(student)
    print(f"\n예상 최종 성적: {score:.1f}점 / 20점 (100점 환산 {score * 5:.0f}점)")
    print(f"예상 등급: {get_grade(score)}")


def feature_b(student):
    """기능 B: 2차 성적이 오르면? (성적 향상 시뮬레이션)"""
    now = predict_score(student)
    print(f"\n현재 예상 최종 성적: {now:.1f}점 (2차 성적 {student['G2']}점 기준)")
    for up in [1, 2, 3]:
        new_student = dict(student)  # 원래 정보는 바꾸지 않고 복사해서 쓴다
        new_student["G2"] = min(20, student["G2"] + up)
        new_score = predict_score(new_student)
        print(f"2차 성적 +{up}점 -> 예상 최종 성적 {new_score:.1f}점 ({new_score - now:+.1f}점)")


def show_menu():
    print("\n===== 학생 최종 성적 예측기 =====")
    print("1. 예상 최종 성적 계산")
    print("2. 2차 성적이 오르면?")
    print("0. 종료")


student = get_student()
while True:
    show_menu()
    choice = input("메뉴 번호: ")
    if choice == "1":
        feature_a(student)
    elif choice == "2":
        feature_b(student)
    elif choice == "0":
        print("프로그램을 종료합니다.")
        break
    else:
        print("메뉴에 있는 번호를 입력하세요.")