# gpio control for sprinkler actuator
# edge/actuator/sprinkler.py

def execute(decision):
    if decision["spray"]:
        print("🚿 Sprinkler ON | Amount:", decision["amount"])
    else:
        print("🚫 Sprinkler OFF")
