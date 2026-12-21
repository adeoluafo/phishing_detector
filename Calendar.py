import calendar

def create_annual_calendar(year):
    # Create a TextCalendar instance with weeks starting on Sunday
    cal = calendar.TextCalendar(firstweekday=6)
    
    # Loop through all months
    for month in range(1, 13):
        # Print the month's calendar
        month_calendar = cal.formatmonth(year, month)
        print(month_calendar)

# Generate calendar for 2026
create_annual_calendar(2027)