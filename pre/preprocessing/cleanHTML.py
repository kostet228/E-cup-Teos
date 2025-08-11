from bs4 import BeautifulSoup

def cleanHTML(html_text):
    soup = BeautifulSoup(html_text, "html.parser")
    cleaned_text = soup.get_text()
    return cleaned_text

