# HW2 — ItemKNN / NeuMF

Q1은 ItemKNN, Q2는 NeuMF로 사용자별 미소비 영화 20개를 추천한다.
주어진 Data를 이용해 추천 알고리즘/모델을 만들어 보고, 완성된 submission.csv 를 kaggle에 제출해보는 과제이다.

## 설치 및 실행

Python 3.10 이상을 사용한다. 다음 명령은 Bash/WSL에서 저장소 루트를 기준으로 실행한다.
다른 가상환경이 활성화되어 있다면 먼저 `deactivate`로 빠져나온다.

```bash
python3 -m venv HW2/.venv
source HW2/.venv/bin/activate
python -m pip install -r HW2/requirements.txt

# Q1
python HW2/run_knn.py

# Q2
python HW2/run_neumf.py
```

과제에서 제공한 `train.csv`, `test.csv`, `sample_submission.csv`는 저장소 루트에 배치한다.
기본 실행은 CPU를 사용한다.

## 실험 설정

- 사용자별 `time_idx`로 정렬해 마지막 20%를 검증 데이터로 사용한다.
  `time_idx`는 소비 순서로 사용하며, 값의 차이를 실제 시간 간격으로 해석하지 않는다.
- 평점 크기와 관계없이 관측된 기록을 소비 이력 1로 변환한다.
- 학습 부분에 등장하는 전체 아이템 중 해당 사용자가 소비한 것을 제외하고 NDCG@20을 계산한다.
  검증에만 등장하는 아이템의 정답도 평가 분모에 포함한다.
- 검증으로 설정을 선택한 뒤 전체 `train.csv`로 재학습해 최종 추천을 생성한다.


## 모델

**ItemKNN:** 아이템 간 cosine similarity를 계산하고, 소비한 이웃 아이템들의 유사도를 합산한다.
`k = 20, 50, 100, 200` 중 검증 NDCG@20이 가장 좋은 값을 선택한다.
이웃 기여가 없는 후보는 학습 데이터의 인기도로 정렬한다.

**NeuMF:** GMF와 MLP를 결합하며, 소비 이력 하나당 음성 아이템 4개를 샘플링해
`BCEWithLogitsLoss`로 학습한다. 최대 20 epoch 중 검증 NDCG@20이 가장 좋은 epoch를 선택하고,
3 epoch 연속 개선이 없으면 중단한다. 전체 데이터 재학습은 선택된 epoch 수만큼 수행한다.
구조는 [논문](https://arxiv.org/abs/1708.05031)과
[저자 코드](https://github.com/hexiangnan/neural_collaborative_filtering)를 참고했다.

## 결과 및 제출

결과는 `HW2/outputs/knn/`과 `HW2/outputs/neumf/`에 각각 저장한다.

| 파일 | 내용 |
| --- | --- |
| `validation.csv` | k 또는 epoch별 검증 결과 |
| `metrics.json` | 실험 설정, 분할 통계 및 선택 결과 |
| `submission.csv` | Kaggle에 제출할 사용자별 추천 20개 |
| `similarity.npz` | KNN 아이템 유사도 행렬 |
| `best_validation.pt`, `final.pt` | NeuMF 검증용 최적 모델과 전체 데이터 재학습 모델 |

`npz`와 `pt`는 모델을 보관하는 파일이며 Git에서 제외한다.

최종 추천에서는 전체 학습 데이터의 소비 이력을 제외한다.
`submission.csv`는 `id,recommendations` 형식이며, movieId 20개를 추천 순서대로 공백으로 연결한다.

실험 결과는 다음과 같다. 로컬 검증과 Kaggle 공개 점수는 평가 대상이 다르다.

| 모델 | 선택된 설정 | 로컬 NDCG@20 | Kaggle Public Score |
| --- | --- | --- | --- |
| ItemKNN | k=100 | 0.143754 | 0.10309 |
| NeuMF | epoch=12, seed=42 | 0.126997 | 0.09014 |

