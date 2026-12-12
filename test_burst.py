from noetic import NoeticMind

m = NoeticMind.create_preloaded(name="EventProbe2")
text = (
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

# Check what _instruction_burst_reply returns
burst = m.language._instruction_burst_reply(text)
print("Burst handler output:")
print(repr(burst))
print("---")

# Now check converse
print("\nFull converse:")
reply = m.converse(text)
print(reply[:800])
