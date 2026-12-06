import json
train = r'D:\BSU\course_Work_2\dataset\processed\train_filtered.backup_20261113_174148.jsonl'
fixed = [421, 2522, 2442, 327, 331, 2425, 237, 150, 231, 505, 165, 501, 2437]
want = set(fixed)
found = {}
n = 0
for l in open(train, encoding='utf-8'):
    if not l.strip():
        continue
    n += 1
    r = json.loads(l)
    if r['problem_id'] in want:
        found[r['problem_id']] = r['input_output']
out = []
out.append('backup lines: %d, found %d of %d' % (n, len(found), len(want)))
for pid in fixed:
    v = found.get(pid)
    if v is None:
        out.append('%d: NOT in backup train' % pid)
    else:
        bad = '\\"' in v
        out.append('%d: corruption_in_backup=%s | %s' % (pid, bad, v[:110]))
open(r'D:\BSU\course_Work_2\dataset\test_dataset\_diff3.txt', 'w', encoding='utf-8').write('\n'.join(out))
print('ok')
