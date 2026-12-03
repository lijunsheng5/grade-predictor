# 학생 최종 성적 예측 모델 만들기
# student-mat.csv 를 읽어서 전처리 -> 알고리즘 비교 -> 튜닝 -> 저장까지 한다.
# 실행: python grade_model.py

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeRegressor

# 1. 데이터 불러오기 (구분자가 쉼표가 아니라 세미콜론이다)
df = pd.read_csv("student-mat.csv", sep=";")
print("데이터 크기:", df.shape)
print("결측치 개수:", df.isna().sum().sum())
print("중복 행 개수:", df.duplicated().sum())

# 2. 전처리
# 최종 성적이 0점인 학생(38명)은 시험을 안 봤거나 중도 포기한 경우로 보여서 제외한다.
# (이 학생들은 결석 횟수도 0으로 적혀 있어서 모델이 결석 0 = 낮은 점수로 잘못 배울 수 있다.)
df = df[df["G3"] > 0].copy()
print("G3=0 제외 후 데이터 크기:", df.shape)
# 예측에 쓸 열만 고른다. higher(대학 진학 희망)는 yes/no 라서 1/0 으로 바꾼다.
df["higher"] = (df["higher"] == "yes").astype(int)
features = ["age", "studytime", "failures", "absences", "goout", "higher", "G1", "G2"]
X = df[features]
y = df["G3"]  # 최종 성적 (0~20점)

# 3. 학습용 / 시험용 나누기 (8:2)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("학습용:", len(X_train), "시험용:", len(X_test))

# 4. 알고리즘 4개 비교
models = {
    "선형 회귀": LinearRegression(),
    "결정 트리": DecisionTreeRegressor(random_state=42),
    "랜덤 포레스트": RandomForestRegressor(random_state=42),
    "그래디언트 부스팅": GradientBoostingRegressor(random_state=42),
}
print("\n[알고리즘 비교]")
for name, model in models.items():
    cv_score = cross_val_score(model, X_train, y_train, cv=5, scoring="r2").mean()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"{name}: 교차검증 R2={cv_score:.4f}, 시험 R2={r2_score(y_test, pred):.4f}, "
          f"MAE={mean_absolute_error(y_test, pred):.3f}")

# 5. 하이퍼파라미터 튜닝 (GridSearchCV)
print("\n[튜닝]")
rf_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 7, None],
    "min_samples_leaf": [1, 3, 5],
}
rf_search = GridSearchCV(RandomForestRegressor(random_state=42), rf_grid, cv=5, scoring="r2")
rf_search.fit(X_train, y_train)
print("랜덤 포레스트 최적 값:", rf_search.best_params_)
print("랜덤 포레스트 교차검증 R2:", round(rf_search.best_score_, 4))

gb_grid = {
    "n_estimators": [50, 100, 200],
    "learning_rate": [0.03, 0.05, 0.1],
    "max_depth": [2, 3],
}
gb_search = GridSearchCV(GradientBoostingRegressor(random_state=42), gb_grid, cv=5, scoring="r2")
gb_search.fit(X_train, y_train)
print("그래디언트 부스팅 최적 값:", gb_search.best_params_)
print("그래디언트 부스팅 교차검증 R2:", round(gb_search.best_score_, 4))

# 6. 교차검증 점수가 더 높은 모델을 최종 모델로 고른다
if rf_search.best_score_ >= gb_search.best_score_:
    best_model = rf_search.best_estimator_
    best_name = "랜덤 포레스트"
else:
    best_model = gb_search.best_estimator_
    best_name = "그래디언트 부스팅"

pred = best_model.predict(X_test)
print(f"\n[최종 모델: {best_name}]")
print("시험 R2:", round(r2_score(y_test, pred), 4))
print("MAE:", round(mean_absolute_error(y_test, pred), 3))

# 변수 중요도
print("\n변수 중요도")
for name, imp in sorted(zip(features, best_model.feature_importances_), key=lambda t: -t[1]):
    print(f"  {name}: {imp:.3f}")

# 7. 모델 저장
joblib.dump(best_model, "grade_model.joblib")
print("\ngrade_model.joblib 으로 저장했다.")