import requests
import json

url = 'http://127.0.0.1:5000/api/search_sketch'
files = {'image': open('c:/Users/scs83/PhysicalProbe/cad_files_a/099a621f119341b1aa42194626fb036c_1-1-10.png', 'rb')}

response = requests.post(url, files=files)
print(f"Status: {response.status_code}")
print("Response Array Length:", len(response.json().get('results', [])))
print(json.dumps(response.json(), indent=2))
