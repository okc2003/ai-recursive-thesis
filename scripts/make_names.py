#!/usr/bin/env python
# Source: SSA 2024 top names (republished as full top-100 lists by The Bump; SSA is the canonical source).
# Girls: first 50; Boys: first 50. This gives us exactly 100 author handles.
# Refs: SSA announcement/list (2024, released May 2025) and SSA baby-names portal.

GIRLS = [
    "Olivia","Emma","Amelia","Charlotte","Mia","Sophia","Isabella","Evelyn","Ava","Sofia",
    "Camila","Harper","Luna","Eleanor","Violet","Aurora","Elizabeth","Eliana","Hazel","Chloe",
    "Ellie","Nora","Gianna","Lily","Emily","Aria","Scarlett","Penelope","Zoe","Ella",
    "Avery","Abigail","Mila","Lucy","Isla","Ivy","Layla","Lainey","Nova","Grace",
    "Willow","Riley","Emilia","Naomi","Elena","Madison","Valentina","Victoria","Stella","Delilah",
]

BOYS = [
    "Liam","Noah","Oliver","Theodore","James","Henry","Mateo","Elijah","Lucas","William",
    "Benjamin","Levi","Ezra","Sebastian","Jack","Daniel","Samuel","Michael","Ethan","Asher",
    "John","Hudson","Luca","Leo","Elias","Owen","Alexander","Dylan","Santiago","Julian",
    "David","Joseph","Matthew","Luke","Jackson","Maverick","Miles","Wyatt","Thomas","Isaac",
    "Jacob","Mason","Gabriel","Anthony","Carter","Logan","Aiden","Grayson","Caleb","Cooper",
]

assert len(GIRLS) == 50 and len(BOYS) == 50

import os, csv
os.makedirs("data/authors", exist_ok=True)

# 1) Flat names file (one per line) for simple consumption
with open("data/authors/names.txt", "w", encoding="utf-8") as f:
    for name in GIRLS + BOYS:
        f.write(name + "\n")

# 2) CSV with rank + sex for provenance
with open("data/authors/names.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["rank","name","sex","source_year"])
    for i, n in enumerate(GIRLS, start=1):
        w.writerow([i, n, "F", 2024])
    for i, n in enumerate(BOYS, start=1):
        w.writerow([i, n, "M", 2024])

print("Wrote data/authors/names.txt and data/authors/names.csv")
