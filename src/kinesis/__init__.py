from gymnasium import register

for kind in ("Planar", "Humanoid"):
    register(
        id=f"Kinesis{kind}Walk-v0", entry_point="kinesis.env:Walker", kwargs={"body": kind.lower()}
    )
