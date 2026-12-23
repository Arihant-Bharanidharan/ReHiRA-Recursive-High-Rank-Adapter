"""Download and verify public inputs into REHIRA_DATA or ./data."""
import urllib.request
from rehira import DATA,digest
ROOT = 'https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/'
FILES = {
    'model.safetensors': (ROOT, '248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707'),
    'tokenizer.json': (ROOT, '8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6'),
    'input.txt': ('https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/',
                  '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed')
}

def verify(fetch=False):
    DATA.mkdir(exist_ok=True,parents=True)
    for name,(prefix,sha) in FILES.items():
        path = DATA/name
        if fetch and not path.exists():
            temp = path.with_suffix('.partial')
            urllib.request.urlretrieve(prefix+name,temp)
            if digest(temp)!=sha:
                raise ValueError('Digest mismatch on '+name)
            temp.rename(path)
        if digest(path)!=sha:
            raise ValueError('Digest mismatch on '+name)

if __name__=='__main__':
    verify(True)
