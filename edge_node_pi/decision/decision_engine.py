def decide(plant_severity_level):
    if plant_severity_level == 0:
        return {"spray": False, "amount": 0}
    elif plant_severity_level == 1:
        return {"spray": True, "amount": 5}
    elif plant_severity_level == 2:
        return {"spray": True, "amount": 10}
    else:
        return {"spray": True, "amount": 20}
