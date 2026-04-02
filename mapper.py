import sys

for line in sys.stdin:
    remove_list = [',', '.', '?', ':', '\'s', ';', '[', ']', '!', ')', '(', '*', '"', '\'']
    for c in remove_list:
        line = line.replace(c, '')
    for word in line.split():
        print(word.strip().lower(), 1)