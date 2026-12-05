# hyean-fomc-superweek-quant-2026

2026년 12월 2주차(12/8~12/12) 연준(Fed) 금리 인상 복귀(25bp vs 50bp) 격돌, 브로드컴(AVGO)·어도비(ADBE) 실적, 선물옵션 동시만기(네 마녀의 날), 미국 11월 CPI '18시간 30분 초변동성' 및 KRX 정기변경 리밸런싱을 Python과 R로 교차 검증하는 정량 분석 저장소입니다.

## 실행 방법

```bash
pip install -r requirements.txt
python -m src.pipeline_workflow --output-dir outputs
pytest -v
