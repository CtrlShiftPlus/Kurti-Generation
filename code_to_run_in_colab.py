import os
os.makedirs('static', exist_ok=True)
os.makedirs('templates', exist_ok=True)



# 1. Install Localtunnel
!npm install -g localtunnel

# 2. Get your Public IP (You will need to paste this into the tunnel page)
print("Your Password for the tunnel is:")
!curl ipv4.icanhazip.com

# 3. Start Flask in the background
import threading
def run_flask():
    !python app.py

threading.Thread(target=run_flask).start()

# 4. Start the Tunnel
!npx localtunnel --port 5000