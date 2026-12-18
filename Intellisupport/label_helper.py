"""Terminal labelling helper for the blind review files.
Usage (from the Intellisupport folder):
    python label_helper.py audit_outputs/review_type.csv type
    python label_helper.py audit_outputs/review_priority.csv priority
    python label_helper.py audit_outputs/review_queue.csv queue
Type a number + Enter to label, s = skip, b = back, q = save and quit.
Progress is saved after every ticket; run it again to resume.
"""
import csv
import re
import sys
import textwrap

OPTIONS = {
    "type": ["Change", "Incident", "Problem", "Request"],
    "priority": ["high", "medium", "low"],
    "queue": ["Billing and Payments", "Customer Service", "General Inquiry",
              "Human Resources", "IT Support", "Product Support",
              "Returns and Exchanges", "Sales and Pre-Sales",
              "Service Outages and Maintenance", "Technical Support"],
}


def clean(t):
    t = re.sub(r"<br\s*/?>", " ", t or "", flags=re.I)
    t = t.replace("\\n", " ")
    return re.sub(r"\s+", " ", t).strip()


def save(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in OPTIONS:
        print(__doc__)
        return
    path, label = sys.argv[1], sys.argv[2]
    opts = OPTIONS[label]
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        fields = rd.fieldnames
        rows = list(rd)
    i = 0
    while i < len(rows) and rows[i].get("human_label", "").strip():
        i += 1
    while 0 <= i < len(rows):
        done = sum(1 for r in rows if r.get("human_label", "").strip())
        print("\n" + "=" * 78)
        print(f"Ticket {i + 1}/{len(rows)}   labelled so far: {done}")
        print("-" * 78)
        print(textwrap.fill(clean(rows[i]["text"])[:1200], 78))
        print("-" * 78)
        for n, o in enumerate(opts, 1):
            print(f"  {n}) {o}")
        print("  s) skip   b) back   q) save & quit")
        c = input("> ").strip().lower()
        if c == "q":
            break
        if c == "s":
            i += 1
        elif c == "b":
            i = max(0, i - 1)
        elif c.isdigit() and 1 <= int(c) <= len(opts):
            rows[i]["human_label"] = opts[int(c) - 1]
            save(path, rows, fields)
            i += 1
        else:
            print("Not valid, try again.")
    save(path, rows, fields)
    done = sum(1 for r in rows if r.get("human_label", "").strip())
    print(f"\nSaved. {done} of {len(rows)} labelled in {path}")


if __name__ == "__main__":
    main()
