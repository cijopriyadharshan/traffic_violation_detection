import requests
import base64

API_KEY = "ZRBKryzeJHpnfH79S5Em"
PROJECT = "helmet-detection-lhyaj"
VERSION = "2"
URL = f"https://detect.roboflow.com/{PROJECT}/{VERSION}?api_key={API_KEY}"

def predict_image(image_bytes):
    try:
        # Base64 encode image
        img_b64 = base64.b64encode(image_bytes).decode("utf-8")
        
        # Send request with timeout
        response = requests.post(
            URL,
            data=img_b64,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30  # 30 seconds timeout
        )
        
        # Check for successful response
        if response.status_code == 200:
            return response.json()
        else:
            # Handle API errors
            error_msg = f"API Error: {response.status_code} - {response.text}"
            return {"error": error_msg, "predictions": []}
    
    except requests.exceptions.RequestException as e:
        # Handle network errors
        return {"error": f"Network error: {str(e)}", "predictions": []}
    except Exception as e:
        # Handle other exceptions
        return {"error": f"Unexpected error: {str(e)}", "predictions": []}