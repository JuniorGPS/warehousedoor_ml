import platform

# Check if we are running on a Raspberry Pi
is_pi = "aarch64" in platform.machine() or "arm" in platform.machine()

if is_pi:
    import RPi.GPIO as GPIO
    RELAY_PIN = 18  # Change to your GPIO pin
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(RELAY_PIN, GPIO.OUT)
else:
    print("⚠️  Not on Pi: Using Mock GPIO")

def unlock_door():
    if is_pi:
        GPIO.output(RELAY_PIN, GPIO.HIGH) # Turn Relay ON
        # Add a delay and turn off in your main loop if needed
    else:
        print("[MOCK HARDWARE] >> 🔓 CLICK! Door Unlocked.")

def lock_door():
    if is_pi:
        GPIO.output(RELAY_PIN, GPIO.LOW) # Turn Relay OFF
    else:
        print("[MOCK HARDWARE] >> 🔒 CLACK. Door Locked.")
        
def cleanup():
    if is_pi:
        GPIO.cleanup()