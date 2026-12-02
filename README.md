# Recommender Systems Coursework

추천시스템 과목의 과제와 프로젝트를 관리하는 저장소다.

| 디렉터리 | 내용 | 실행 안내 |
| --- | --- | --- |
| `HW1/` | RecBole 기반 KNN, BPR, SLIM, EASE 실험과 결과 | [HW1 설치 및 실행](#hw1) |
| `HW2/` | ItemKNN·NeuMF 학습, 검증, Top-20 추천 | [HW2 README](HW2/README.md) |
| `Project/` | EASE·SASRec·ItemKNN 순위 결합으로 Top-20 추천 | [Project README](Project/README.md) |

## 설치 및 실행

Python 3.10과 Git을 권장한다. 설치·실행 명령은 Bash/WSL 기준이며 저장소 루트에서 실행한다.

```bash
git clone https://github.com/carjh0621/Recommend_sys_lab.git
cd Recommend_sys_lab
```

HW1은 포함된 RecBole 소스와 NumPy 1.x를 사용하며, HW2는 RecBole 없이 실행한다.
실행 환경은 `HW1/recbole_env`, `HW2/.venv`, `Project/.venv`로 각각 관리한다.
가상환경은 Git에 포함하지 않으며 각 과제의 의존성 파일로 새로 설치한다.
환경을 바꿀 때는 활성화된 환경에서 `deactivate`를 실행한 뒤 다른 환경을 활성화한다.

### HW1

처음 내려받은 환경에서는 가상환경과 의존성을 설치한다.
`python3`가 Python 3.10을 가리키는 경우 `python3.10` 대신 사용할 수 있다.

```bash
python3.10 -m venv HW1/recbole_env
source HW1/recbole_env/bin/activate
python -m pip install --upgrade pip
python -m pip install -r HW1/requirements.txt
python -m pip install -e ./HW1/RecBole
```

설치가 끝난 환경에서는 `source HW1/recbole_env/bin/activate`로 활성화한 뒤 실행한다.
실험에 필요한 matplotlib과 NumPy·Ray의 호환 조건은 `HW1/requirements.txt`에 지정되어 있다.
RecBole의 나머지 의존성은 포함된 소스를 설치할 때 함께 설치된다.

```bash
python HW1/RecBole/run_knn_experiment.py
python HW1/RecBole/run_bpr_experiment.py
python HW1/RecBole/run_item_to_item_experiment.py
```

실험 결과와 로그는 `HW1/RecBole/` 아래에 저장된다. 같은 이름의 결과 파일은 덮어쓴다.
Item-to-item 실험은 기존 결과 CSV가 있으면 이를 읽어 표 이미지만 생성한다.
SLIM·EASE를 다시 학습하려면 `--rerun`을 붙인다. 이때도 기존 KNN k=100 결과가 있으면 재사용한다.
CPU 실행은 명령 끝에 `--use_gpu=False`를 붙인다.
RecBole 자체의 사용법은 [포함된 README](HW1/RecBole/README.md)를 참고한다.

### HW2

[HW2 README](HW2/README.md)의 설치·실행 안내를 따른다.
의존성은 `HW2/requirements.txt`로 설치한다.

### Project

[Project README](Project/README.md)의 설치·실행 안내를 따른다.
`Project/.venv`와 `Project/requirements.txt`로 독립된 환경을 구성한다.
실험 설정과 검증 결과는 [결과 기록](Project/outputs/exploratory_rank/historical_result.json)에서 확인할 수 있다.

## 데이터 및 결과

- HW1은 `HW1/RecBole/`에 포함된 MovieLens 100K 데이터를 사용한다.
- HW2는 제공된 `train.csv`, `test.csv`, `sample_submission.csv`를 저장소 루트에 배치한다.
- HW1의 실험 결과는 `HW1/RecBole/`, HW2의 생성 결과는 `HW2/outputs/`에 저장한다.
- 모델 가중치, 가상환경 및 로컬 설정은 Git에서 제외한다. 결과 CSV·JSON은 코드와 함께 관리할 수 있다.

과제 설명 PDF는 이 저장소의 공개 파일에 포함하지 않는다.
