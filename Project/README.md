# RS_Project

EASE, SASRec, ItemKNN으로 사용자에게 아직 보지 않은 영화 20편을 추천한다. 각 모델의 영화 순위를 역순위 점수로 변환하고, 사용자 학습 이력의 길이에 따른 비중으로 합산한다.

## 실행

Linux 또는 WSL에서 Python 3.10을 사용한다. 대회에서 제공한 `train.csv`, `test.csv`, `sample_submission.csv`를 저장소 루트에 둔 뒤 실행한다.

```bash
python3.10 -m venv Project/.venv
Project/.venv/bin/python -m pip install -r Project/requirements.txt
Project/.venv/bin/python Project/rank_baseline.py
```

기본 실행은 전체 데이터로 세 모델을 학습하고 추천 CSV를 생성한다. 시간순 검증을 실행하려면 `--split temporal`을 붙인다. 롤링과 무작위 검증은 각각 `--split rolling`과 `--split random`을 사용한다.

## 결과

최종 구성의 Kaggle Public NDCG@20은 **0.14450**이다. 로컬 NDCG@20은 시간순 **0.16176**, 롤링 **0.15750**, 무작위 **0.26686**이었다. [실험 설정 및 결과 기록](outputs/exploratory_rank/historical_result.json)

추천 CSV는 588명에게 미시청 영화 20편씩 제공하며, 재현 실행에서 당시 파일의 SHA-256과 일치했다. [추천 CSV](outputs/exploratory_rank/submission_exploratory_rank.csv) · [재현 검증 결과](outputs/exploratory_rank/rebuild_result.json)
