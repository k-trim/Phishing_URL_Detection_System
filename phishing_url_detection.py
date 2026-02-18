import pandas as pd
import re
from urllib.parse import urlparse 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier 
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
from flask import Flask, request, render_template_string
import matplotlib.pyplot as plt
import seaborn as sns
import math

def shannon_entropy(s):
    # for entropy
    from collections import Counter
    p, lns = Counter(s), float(len(s))
    return -sum(count/lns * math.log2(count/lns) for count in p.values())


def extract_features(url):
    features = {}
    features['url_len'] = len(url)

# misleading feature but increases accuracy 
    features['has_https'] = 1 if url.startswith('https') else 0
    
    features['count_dots'] = url.count('.')
    features['has_at_symbol'] = 1 if '@' in url else 0


    #features['has_double_slash'] = 1 if '//' in urlparse(url).path else 0
    features['count_hyphen'] = url.count('-')
    domain = urlparse(url).netloc
    
    # rare
    features['is_ip_address'] = 1 if re.match(r'^\d{1,3}(\.\d{1,3}){3}$', domain) else 0

    features['count_subdirs'] = url.count('/')
    features['count_params'] = url.count('?') + url.count('&')
    features['count_digits'] = sum(c.isdigit() for c in url)
    features['count_special_chars'] = sum(c in ['=', '%', '_', '~'] for c in url)
    features['domain_len'] = len(domain)
    features['count_subdomains'] = domain.count('.') - 1  # exclude TLD
    features['entropy_domain'] = shannon_entropy(domain)

    
    trusted_domains = ["google.com", "microsoft.com", "paypal.com", "amazon.com"]
    features['is_trusted_domain'] = 1 if any(domain == td or domain.endswith("." + td) for td in trusted_domains) else 0



    sus_words = ['login','secure','account','bank','update','free','verify','paypal']
    count_sus = sum(word in url.lower() for word in sus_words)

    if features['is_trusted_domain'] == 1:
        features['count_sus_words'] = 0
    else:
        features['count_sus_words'] = count_sus

    return features

df = pd.read_csv("malicious_phish.csv")
df = df[df['type'].isin(['benign', 'phishing'])]
df['label'] = df['type'].map({'benign':0, 'phishing':1})

df = df.dropna(subset=['url'])      
df['url'] = df['url'].astype(str)


# Separating classes
benign_df = df[df['label'] == 0]
phish_df = df[df['label'] == 1]

# Take equal number from each
sample_size = min(len(benign_df), len(phish_df), 150000)  # max 10k wper class
df_balanced = pd.concat([benign_df.sample(sample_size, random_state=42),
                         phish_df.sample(sample_size, random_state=42)])

# shuffling rows
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)


features = pd.DataFrame([extract_features(u) for u in df_balanced['url']])
df_balanced = pd.concat([df_balanced.reset_index(drop=True), features.reset_index(drop=True)], axis=1)




'''

plt.figure(figsize=(8,5))
sns.histplot(data=df_balanced, x="url_len", hue="label", bins=50, alpha=0.6)
plt.title("URL Length (Benign vs Phishing)")
plt.show()


plt.figure(figsize=(6,4))
sns.boxplot(data=df_balanced, x="label", y="count_dots")
plt.title("Dots in URL")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(data=df_balanced, x="label", y="count_hyphen")
plt.title("Hyphens in URL")
plt.show()

binary_features = ['has_https', 'has_at_symbol', 'has_double_slash', 'is_ip_address']
for col in binary_features:
    plt.figure(figsize=(6,4))
    sns.countplot(data=df_balanced, x=col, hue="label")
    plt.title(f"{col} (Benign vs Phishing)")
    plt.show()
'''


X = features
y = df_balanced['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state=42, stratify=y)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"f1 score: {f1:.2f}")


app = Flask(__name__)

HTML_TEMPLATE = """
<!doctype html>
<html>
<head>
    <title>Phishing URL Detector</title>
</head>
<body>
    <h2>Phishing URL Detector</h2>
    <form action="" method="post">
        <input type="text" name="url" placeholder="Enter website URL" size="50" required>
        <button type="submit">Check</button>
    </form>
    {% if prediction is not none %}
        {% if prediction == "Legitimate" %}
            <h3 style="color:green;">Result for {{ url }}: {{ prediction }}</h3>
        {% else %}
            <h3 style="color:red;">Result for {{ url }}: {{ prediction }}</h3>
        {% endif %}
    {% endif %}
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    url = ""
    if request.method == 'POST':
        url = request.form['url']
        feats = pd.DataFrame([extract_features(url)])
        domain = urlparse(url).netloc.lower()
        if domain.startswith("www."):
            domain = domain[4:]

        trusted_domains = ["google.com", "microsoft.com", "paypal.com", "amazon.com"]
        if any(domain == td or domain.endswith("." + td) for td in trusted_domains):
            prediction = "Legitimate"   # force trusted
        else:
            pred = model.predict(feats)[0]
            prediction = "Fraudulent (Phishing)" if pred == 1 else "Legitimate"
    return render_template_string(HTML_TEMPLATE, prediction=prediction, url=url)


if __name__ == "__main__":
    app.run(debug=True)