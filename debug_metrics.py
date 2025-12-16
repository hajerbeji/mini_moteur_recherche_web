import os
import csv
import sys

# Replicate app.py path logic
BASE_DIR = os.path.dirname(os.path.abspath("src/app.py")) 
# Note: In app.py it uses __file__. If we run this script from root, we need to simulate.
# Let's use hardcoded logic closer to reality.

# Assumption: running from project root
PROJECT_ROOT = os.getcwd() 
print(f"CWD: {PROJECT_ROOT}")

CSV_FILE = os.path.join(PROJECT_ROOT, 'results', 'evaluation_report.csv')
print(f"Target CSV: {CSV_FILE}")

if not os.path.exists(CSV_FILE):
    print("❌ File not found!")
    sys.exit(1)

print("✅ File exists. Content preview:")
with open(CSV_FILE, 'r', encoding='utf-8') as f:
    print(f.read())

print("-" * 20)
print("Testing DictReader...")

try:
    with open(CSV_FILE, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        print(f"Headers: {reader.fieldnames}")
        count = 0
        for row in reader:
            count += 1
            print(f"Row {count}: {row}")
            map_val = float(row.get('MAP', 0))
            print(f" -> MAP: {map_val}")
            
    if count == 0:
        print("❌ 0 rows read.")
    else:
        print(f"✅ Executed successfully. Read {count} rows.")

except Exception as e:
    print(f"❌ Exception: {e}")
