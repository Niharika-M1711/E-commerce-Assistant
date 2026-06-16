import os
import re
import csv
from paddleocr import PaddleOCR

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

BASE = "C:\\Users\\hi\\Documents\\paddleOCR"

CATEGORIES = ["degraded", "printed", "dense_text", 
              "handwritten", "receipts", "scene_text"]

def clean(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return re.sub(r'\s+', ' ', text).strip()

def cer(ocr, gt):
    o, g = ocr.lower(), gt.lower()
    if not g: return 0.0
    m = [[0]*(len(o)+1) for _ in range(len(g)+1)]
    for i in range(len(g)+1): m[i][0] = i
    for j in range(len(o)+1): m[0][j] = j
    for i in range(1, len(g)+1):
        for j in range(1, len(o)+1):
            m[i][j] = m[i-1][j-1] if g[i-1]==o[j-1] else 1+min(m[i-1][j], m[i][j-1], m[i-1][j-1])
    return round(m[len(g)][len(o)] / len(g), 4)

def wer(ocr, gt):
    o, g = clean(ocr).split(), clean(gt).split()
    if not g: return 0.0
    m = [[0]*(len(o)+1) for _ in range(len(g)+1)]
    for i in range(len(g)+1): m[i][0] = i
    for j in range(len(o)+1): m[0][j] = j
    for i in range(1, len(g)+1):
        for j in range(1, len(o)+1):
            m[i][j] = m[i-1][j-1] if g[i-1]==o[j-1] else 1+min(m[i-1][j], m[i][j-1], m[i-1][j-1])
    return round(m[len(g)][len(o)] / len(g), 4)

def accuracy(ocr, gt):
    g = clean(gt).split()
    o = set(clean(ocr).split())
    if not g: return 0.0
    return round(sum(1 for w in g if w in o) / len(g) * 100, 1)

def why_failing(missing, category):
    reasons = []
    if any(re.search(r'\d', w) for w in missing):
        reasons.append("Numbers misread or missed")
    if any(len(w) <= 2 for w in missing):
        reasons.append("Short words skipped")
    notes = {
        "handwritten" : "PaddleOCR not trained on cursive handwriting",
        "degraded"    : "Faded ink and noise reduce contrast",
        "scene_text"  : "Low resolution and background clutter",
        "dense_text"  : "Words too close together get merged",
        "receipts"    : "Thin fonts and table structure cause errors",
        "printed"     : "Special characters like R&D cause mismatches"
    }
    if category in notes:
        reasons.append(notes[category])
    return reasons


ocr = PaddleOCR(lang='en')
summary = []

for category in CATEGORIES:
    img_dir = os.path.join(BASE, category, "images")
    gt_dir  = os.path.join(BASE, category, "ground_truth")

    print(f"\n{'='*50}")
    print(f"  {category.upper()}")
    print(f"{'='*50}")

    rows     = []
    extracted = []

    for img in sorted(os.listdir(img_dir)):
        idx   = img.split('_')[-1].replace('.png','')
        gt_f  = [f for f in os.listdir(gt_dir) if idx in f]
        if not gt_f: continue

        gt_text  = open(os.path.join(gt_dir, gt_f[0]), encoding='utf-8').read().strip().replace('-e','')
        result   = list(ocr.predict(os.path.join(img_dir, img)))

        ocr_text = ""
        conf     = 0.0
        if result and isinstance(result[0], dict):
            words    = result[0].get("rec_texts", [])
            scores   = result[0].get("rec_scores", [])
            ocr_text = " ".join(words)
            if scores:
                conf = round(sum(scores)/len(scores)*100, 1)

        acc  = accuracy(ocr_text, gt_text)
        c    = cer(clean(ocr_text), clean(gt_text))
        w    = wer(ocr_text, gt_text)
        miss = sorted(set(clean(gt_text).split()) - set(clean(ocr_text).split()))

        print(f"\n  Image      : {img}")
        print(f"  Accuracy   : {acc}%")
        print(f"  CER        : {round(c*100,1)}%")
        print(f"  WER        : {round(w*100,1)}%")
        print(f"  Confidence : {conf}%")
        print(f"  Missing    : {len(miss)} words")
        if miss:
            print(f"  Examples   : {', '.join(miss[:5])}")
        print(f"  Why failing:")
        for r in why_failing(miss, category):
            print(f"    - {r}")

        rows.append({
            'image': img, 'accuracy': acc,
            'cer': round(c*100,1), 'wer': round(w*100,1),
            'confidence': conf, 'missing': len(miss)
        })
        extracted.append({
            'image'     : img,
            'gt_text'   : gt_text,
            'ocr_text'  : ocr_text,
            'match'     : 'YES' if accuracy(ocr_text, gt_text) >= 80 else 'NO'
        })

    if not rows: continue

    avg_acc  = round(sum(r['accuracy'] for r in rows)/len(rows), 1)
    avg_cer  = round(sum(r['cer']      for r in rows)/len(rows), 1)
    avg_wer  = round(sum(r['wer']      for r in rows)/len(rows), 1)

    # save metrics csv
    with open(os.path.join(BASE, f"{category}_results.csv"), 'w', newline='') as f:
        w2 = csv.DictWriter(f, fieldnames=['image','accuracy','cer','wer','confidence','missing'])
        w2.writeheader()
        w2.writerows(rows)
        w2.writerow({'image':'AVERAGE','accuracy':avg_acc,'cer':avg_cer,'wer':avg_wer,'confidence':'','missing':''})

    # save extracted text csv
    with open(os.path.join(BASE, f"{category}_extracted.csv"), 'w', newline='', encoding='utf-8') as f:
        w3 = csv.DictWriter(f, fieldnames=['image','gt_text','ocr_text','match'])
        w3.writeheader()
        w3.writerows(extracted)

    print(f"\n  Average: Accuracy={avg_acc}%  CER={avg_cer}%  WER={avg_wer}%")
    summary.append({'category':category,'accuracy':avg_acc,'cer':avg_cer,'wer':avg_wer})

# final summary
print(f"\n{'='*50}")
print("  FINAL SUMMARY")
print(f"{'='*50}")
print(f"  {'Category':<15} {'Accuracy':>9} {'CER':>6} {'WER':>6}")
print(f"  {'-'*38}")
for r in summary:
    print(f"  {r['category']:<15}{r['accuracy']:>8}%{r['cer']:>6}%{r['wer']:>6}%")

with open(os.path.join(BASE, "final_summary.csv"), 'w', newline='') as f:
    w4 = csv.DictWriter(f, fieldnames=['category','accuracy','cer','wer'])
    w4.writeheader()
    w4.writerows(summary)

print("\n  Done. Check your paddleOCR folder for CSV files.")