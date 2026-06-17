import json
import os

# Create tiny test file with 10 candidates
with open('data/India_runs_data_and_ai_challenge/candidates.jsonl', 'r') as f:
    lines = []
    for i, line in enumerate(f):
        if i >= 10:
            break
        lines.append(line)

with open('tiny_test.jsonl', 'w') as f:
    f.writelines(lines)

print('Created tiny_test.jsonl with 10 candidates')
print('File size: {} bytes'.format(os.path.getsize('tiny_test.jsonl')))