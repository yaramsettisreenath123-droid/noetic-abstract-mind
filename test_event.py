from noetic import NoeticMind

m = NoeticMind.create_preloaded(name="EventProbe")
reply = m.converse(
    "Plan a community event.\n\n"
    "Constraints:\n"
    "- Budget: $5000\n"
    "- 100 attendees\n"
    "- Indoor venue\n\n"
    "Remember these constraints.\n\n"
    "Now add live music.\n"
    "Now add free food.\n"
    "Now increase attendance to 300.\n"
    "Now review the plan and identify every constraint conflict."
)
print(reply[:1500])
