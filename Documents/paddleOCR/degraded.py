import os
import re
import csv
from paddleocr import PaddleOCR

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"


def calculate_cer(ocr_text, gt_text):
    ocr_text = ocr_text.lower().strip()
    gt_text  = gt_text.lower().strip()

    if len(gt_text) == 0:
        return 0.0

    rows = len(gt_text) + 1
    cols = len(ocr_text) + 1
    m    = [[0] * cols for _ in range(rows)]

    for i in range(rows): m[i][0] = i
    for j in range(cols): m[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            if gt_text[i-1] == ocr_text[j-1]:
                m[i][j] = m[i-1][j-1]
            else:
                m[i][j] = 1 + min(
                    m[i-1][j],
                    m[i][j-1],
                    m[i-1][j-1]
                )

    return round(m[rows-1][cols-1] / len(gt_text), 4)


def calculate_wer(ocr_text, gt_text):
    ocr_words = clean(ocr_text).split()
    gt_words  = clean(gt_text).split()

    if len(gt_words) == 0:
        return 0.0

    rows = len(gt_words) + 1
    cols = len(ocr_words) + 1
    m    = [[0] * cols for _ in range(rows)]

    for i in range(rows): m[i][0] = i
    for j in range(cols): m[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            if gt_words[i-1] == ocr_words[j-1]:
                m[i][j] = m[i-1][j-1]
            else:
                m[i][j] = 1 + min(
                    m[i-1][j],
                    m[i][j-1],
                    m[i-1][j-1]
                )

    return round(m[rows-1][cols-1] / len(gt_words), 4)


def accuracy(ocr_text, gt_text):
    gt_words  = clean(gt_text).split()
    ocr_set   = set(clean(ocr_text).split())
    if not gt_words:
        return 0.0
    matched = sum(1 for w in gt_words if w in ocr_set)
    return round(matched / len(gt_words) * 100, 1)


def clean(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


ocr = PaddleOCR(lang='en')

image_folder = "C:\\Users\\hi\\Documents\\paddleOCR\\printed\\images"
gt_folder    = "C:\\Users\\hi\\Documents\\paddleOCR\\printed\\ground_truth"

images = sorted(os.listdir(image_folder))

print("=" * 55)
print("PRINTED DOCUMENTS - PaddleOCR Evaluation")
print("=" * 55)

all_results = []

for image_name in images:
    image_path = os.path.join(image_folder, image_name)

    index = image_name.split('_')[-1].replace('.png', '')
    gt_matches = [
        f for f in os.listdir(gt_folder)
        if index in f and f.endswith('.txt')
    ]
    if not gt_matches:
        print(f"No ground truth for {image_name}")
        continue

    gt_text = open(
        os.path.join(gt_folder, gt_matches[0]),
        encoding='utf-8'
    ).read().strip().replace('-e', '').strip()

    result = list(ocr.predict(image_path))

    ocr_text   = ""
    confidence = 0.0
    if result and isinstance(result[0], dict):
        words      = result[0].get("rec_texts", [])
        scores     = result[0].get("rec_scores", [])
        ocr_text   = " ".join(words)
        if scores:
            confidence = round(sum(scores) / len(scores) * 100, 1)

    acc     = accuracy(ocr_text, gt_text)
    cer     = calculate_cer(clean(ocr_text), clean(gt_text))
    wer     = calculate_wer(ocr_text, gt_text)

    gt_words  = set(clean(gt_text).split())
    ocr_words = set(clean(ocr_text).split())
    missing   = sorted(gt_words - ocr_words)

    print(f"\nImage      : {image_name}")
    print(f"Accuracy   : {acc}%")
    print(f"CER        : {round(cer * 100, 1)}%")
    print(f"WER        : {round(wer * 100, 1)}%")
    print(f"Confidence : {confidence}%")
    print(f"Missing    : {len(missing)} words")
    if missing:
        print(f"Examples   : {', '.join(missing[:6])}")

    all_results.append({
        'image'     : image_name,
        'accuracy'  : acc,
        'cer'       : round(cer * 100, 1),
        'wer'       : round(wer * 100, 1),
        'confidence': confidence,
        'missing'   : len(missing)
    })

print("\n" + "=" * 55)
print("SUMMARY")
print("=" * 55)
print(f"\n{'Image':<25} {'Acc':>6} {'CER':>6} {'WER':>6} {'Conf':>6}")
print("-" * 55)
for r in all_results:
    print(
        f"{r['image']:<25}"
        f"{r['accuracy']:>6}%"
        f"{r['cer']:>6}%"
        f"{r['wer']:>6}%"
        f"{r['confidence']:>6}%"
    )

avg_acc  = round(sum(r['accuracy']   for r in all_results) / len(all_results), 1)
avg_cer  = round(sum(r['cer']        for r in all_results) / len(all_results), 1)
avg_wer  = round(sum(r['wer']        for r in all_results) / len(all_results), 1)
avg_conf = round(sum(r['confidence'] for r in all_results) / len(all_results), 1)

print("-" * 55)
print(
    f"{'AVERAGE':<25}"
    f"{avg_acc:>6}%"
    f"{avg_cer:>6}%"
    f"{avg_wer:>6}%"
    f"{avg_conf:>6}%"
)

csv_path = "C:\\Users\\hi\\Documents\\paddleOCR\\printed_results.csv"
with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=[
        'image', 'accuracy', 'cer', 'wer', 'confidence', 'missing'
    ])
    writer.writeheader()
    writer.writerows(all_results)
    writer.writerow({
        'image'     : 'AVERAGE',
        'accuracy'  : avg_acc,
        'cer'       : avg_cer,
        'wer'       : avg_wer,
        'confidence': avg_conf,
        'missing'   : ''
    })

print(f"\nCSV saved to: {csv_path}")