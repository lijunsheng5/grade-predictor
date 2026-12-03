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


def feature_c(student):
    """기능 C: 합격 판정과 목표 점수에 필요한 2차 성적"""
    score = predict_score(student)
    if score >= 12:
        status = "안전"
    elif score >= 10:
        status = "주의 (합격선 10점에 가깝다)"
    else:
        status = "위험 (합격선 10점 미만)"
    print(f"\n예상 최종 성적 {score:.1f}점 -> 합격 판정: {status}")

    target = ask_int("목표 최종 성적 (1~20): ", 1, 20)
    # 2차 성적을 0점부터 20점까지 올려 가며 목표를 처음 넘는 점수를 찾는다
    for g2 in range(0, 21):
        test_student = dict(student)
        test_student["G2"] = g2
        if predict_score(test_student) >= target:
            print(f"목표 {target}점을 넘으려면 2차 성적이 약 {g2}점 이상이어야 한다.")
            return
    print(f"현재 조건에서는 2차 성적을 20점 받아도 목표 {target}점에 닿기 어렵다.")


def show_menu():
    print("\n===== 학생 최종 성적 예측기 =====")
    print("1. 예상 최종 성적 계산")
    print("2. 2차 성적이 오르면?")
    print("3. 합격 판정과 목표 점수 계산")
    print("0. 종료")


student = get_student()
while True:
    show_menu()
    choice = input("메뉴 번호: ")
    if choice == "1":
        feature_a(student)
    elif choice == "2":
        feature_b(student)
    elif choice == "3":
        feature_c(student)
    elif choice == "0":
        print("프로그램을 종료합니다.")
        break
    else:
        print("메뉴에 있는 번호를 입력하세요.")