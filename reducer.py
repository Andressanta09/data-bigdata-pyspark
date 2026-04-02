import sys

current_key, current_count = None, 0
for line in sys.stdin:
    key, value = line.split()
    if key != current_key:
        if current_key:
            print(current_key, current_count)
        current_key = key
        current_count = 1
    else:
        current_count += 1
print(current_key, current_count)