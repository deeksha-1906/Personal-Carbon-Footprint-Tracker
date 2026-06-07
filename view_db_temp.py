import sqlite3
from pathlib import Path

# Try common locations: project root and instance/ subfolder
proj_root = Path(r"C:\Users\busha\Documents\MajorProject")
possible = [proj_root / "carbon_app.db", proj_root / "instance" / "carbon_app.db"]
db_path = None
for p in possible:
    if p.exists():
        db_path = p
        break
if db_path is None:
    print("DB not found in expected locations:")
    for p in possible:
        print(" ", p)
    raise SystemExit(1)
else:
    print("Using DB:", db_path)

conn = sqlite3.connect(str(db_path))
cur = conn.cursor()

cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
tables = [r[0] for r in cur.fetchall()]
print("Tables:", tables)

for t in tables:
    print('\n=== Table:', t, '===')
    try:
        cur.execute(f"PRAGMA table_info('{t}')")
        cols = cur.fetchall()
        col_names = [c[1] for c in cols]
        print('Columns:')
        for c in cols:
            print(' ', c)
    except Exception as e:
        print('  Could not get columns for', t, ':', e)
        col_names = []
    try:
        cur.execute(f"SELECT * FROM '{t}' LIMIT 5;")
        rows = cur.fetchall()
        print('Sample rows (up to 5):')
        if col_names:
            for r in rows:
                # print as a dict of column -> value so sensitive columns like 'password' are explicit
                row_dict = {col_names[i]: r[i] for i in range(min(len(col_names), len(r)))}
                print(' ', row_dict)
        else:
            for r in rows:
                print(' ', r)
        # If this is the user table, ensure password field is shown clearly
        if t.lower() in ('user', 'users'):
            print('\nDetailed users:')
            cur.execute("SELECT id, username, email, password, created_at, is_admin FROM user LIMIT 50;")
            urows = cur.fetchall()
            for ur in urows:
                print(' ', {'id': ur[0], 'username': ur[1], 'email': ur[2], 'password': ur[3], 'created_at': ur[4], 'is_admin': ur[5]})
    except Exception as e:
        print('  Could not SELECT from', t, ':', e)

conn.close()
