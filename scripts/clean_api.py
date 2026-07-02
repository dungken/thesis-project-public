import re

def clean_api():
    with open('frontend/src/services/api.ts', 'r') as f:
        content = f.read()

    # Change BASE variables to just use BASE_URL where needed, or replace them in the text
    content = re.sub(r'const CHATBOT_BASE = .*?\n', '', content)
    content = re.sub(r'const SKILL_BASE = .*?\n', '', content)
    content = re.sub(r'const CAREER_BASE = .*?\n', '', content)
    content = re.sub(r'const NER_BASE = .*?\n', '', content)
    content = re.sub(r'const AUTH_BASE = .*?\n', '', content)
    content = re.sub(r'const CHAT_BASE = .*?\n', '', content)
    
    content = content.replace('${SKILL_BASE}', '${BASE_URL}')
    content = content.replace('${CAREER_BASE}', '${BASE_URL}')
    content = content.replace('${NER_BASE}', '${BASE_URL}')
    content = content.replace('${CHATBOT_BASE}', '${BASE_URL}')
    content = content.replace('${AUTH_BASE}', '${BASE_URL}/auth')
    content = content.replace('${CHAT_BASE}', '${BASE_URL}/chats')

    # Now let's remove block of exports that are unused.
    # It's easier to just leave them if they don't break anything, but the user wants to remove unused code.
    # Actually, if we just remove the exports, it's fine.
    apis_to_remove = [
        'userApi', 'chatCrudApi', 'chatbotApi', 'memoryApi', 'collectorApi', 
        'courseApi', 'careerApi', 'nerApi', 'jdApi', 'cvBuilderApi', 
        'feedbackApi', 'templateApi', 'monitoringApi', 'adminApi'
    ]
    
    for api in apis_to_remove:
        # Regex to remove export const apiName = { ... };
        pattern = re.compile(r'export const ' + api + r' = \{.*?\n\};\n', re.DOTALL)
        content = pattern.sub('', content)

    with open('frontend/src/services/api.ts', 'w') as f:
        f.write(content)

if __name__ == '__main__':
    clean_api()
