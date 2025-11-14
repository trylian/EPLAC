import requests
import json

topics = ["AI Ethics", "Climate Policy", "Education Reform"]


def get_url():
    url = "https://api.deepseek.com/v1/chat/completions"
    headers = {
        "Authorization": "Bearer sk-9b747efd550941c3a1346759c925a37e",
        "Content-Type": "application/json"
    }

    prompt_template = """Generate 50 claim-counterattack argument pairs about {topic} with:
    1. Claims supporting mainstream views
    2. Attacks citing specific studies
    3. Mark argument strategies like [Analogy]"""


    for topic in topics:
        data = {
            "model": "deepseek-chat",
            "messages": [{
                "role": "user",
                "content": prompt_template.format(topic=topic)
            }],
            "temperature": 0.7,
            "max_tokens": 3000
        }
        response = requests.post(url, headers=headers, json=data)
        if response.status_code != 200:
            print(response.text)
            break
        print('wait a minute')
        print(topic)
        with open(f"{topic}_pairs.json", "w") as f:
            json.dump(response.json(), f, indent=2)

def do1(topic):
    with open(f"{topic}_pairs.json", 'r', encoding='utf-8') as file:
        jsondata=json.load(file)
        content_list = jsondata['choices'][0]['message']['content'].split('\n\n---\n\n')
        i=0
        contents=[]
        content_ab=content_list[1].split('### ')
        for k in range(1,len(content_ab)-1):
            content_ab1=content_ab[k].split('\n')
            content = {
                'id': i,
                "text_a": content_ab1[2].split('**')[2],
                'text_b': content_ab1[1].split('**')[2],
                'label': 1
            }
            i=i+1
            contents.append(content)
        with open(f"{topic}_content.json", 'w', encoding='utf-8') as f:
            for jl in contents:
                line = json.dumps(jl, ensure_ascii=False)
                f.write(f'{line}\n')

do1(topics[2])