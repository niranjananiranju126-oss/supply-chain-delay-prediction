import math

def calculate_eoq(annual_demand, order_cost, holding_cost):
    if annual_demand <= 0 or order_cost <= 0 or holding_cost <= 0:
        return 0.0
    return round(math.sqrt((2.0 * annual_demand * order_cost) / holding_cost), 2)

def calculate_safety_stock(daily_demand_std, lead_time_days, service_level_z=1.65):
    if daily_demand_std <= 0 or lead_time_days <= 0:
        return 0.0
    return round(service_level_z * daily_demand_std * math.sqrt(lead_time_days), 2)

def calculate_reorder_point(avg_daily_demand, lead_time_days, safety_stock):
    return round(max(0.0, avg_daily_demand * lead_time_days) + safety_stock, 2)
