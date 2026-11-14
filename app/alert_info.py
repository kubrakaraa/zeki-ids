"""Uyarı detay sayfası için açıklama metinleri ve karar etiketlerinin çözümlenmesi."""
from __future__ import annotations

import re

# Kural (imza) motorunun kuralları — ne anlama geldikleri
RULE_DESC = {
    "PortScan": "Bir cihaz kısa sürede aynı hedefin çok sayıda farklı portuna bağlanmayı denedi. "
                "Saldırganlar saldırıdan önce hangi servislerin açık olduğunu bu şekilde keşfeder.",
    "HostSweep": "Bir cihaz kısa sürede ağdaki çok sayıda farklı cihaza ulaşmaya çalıştı "
                 "(ağ keşfi). Ağda hangi cihazların açık olduğunu bulmaya yönelik bir davranıştır.",
    "SynFlood": "Bir hedefe çok kısa sürede çok sayıda bağlantı başlatma isteği (TCP SYN) gönderildi. "
                "Amaç hedefin kaynaklarını tüketip hizmet veremez hale getirmektir (DoS).",
    "IcmpFlood": "Bir hedefe kısa sürede çok sayıda ping (ICMP) gönderildi. Hizmet engelleme veya "
                 "ağ keşfi amaçlı olabilir.",
    "RstSpike": "Bir cihaz çok sayıda kapalı porta bağlanmaya çalıştı ve hedef bunları reddetti "
                "(TCP RST). Bu, tarama davranışının bir belirtisidir.",
    "BruteForce": "Bir giriş servisine (SSH, RDP, FTP, veritabanı vb.) kısa sürede çok sayıda "
                  "bağlantı denemesi yapıldı. Şifre tahmin etme (kaba kuvvet) girişimi olabilir.",
    "SuspiciousPort": "Arka kapı ve zararlı yazılımların sık kullandığı bilinen bir porta bağlantı "
                      "yapıldı. Meşru bir kullanım da olabilir; bu yüzden tek başına engelleme yapılmaz.",
    "SSH-BruteForce": "SSH sunucusunda kısa sürede çok sayıda başarısız giriş denemesi görüldü.",
    "SSH-BasariliBruteForce": "Çok sayıda başarısız denemenin ardından aynı adresten başarılı giriş "
                              "yapıldı. Hesabın ele geçirilmiş olma ihtimali yüksektir.",
    "Windows-4625": "Windows'ta kısa sürede çok sayıda başarısız oturum açma (Olay Kimliği 4625) kaydı görüldü.",
    "Web-SQLEnjeksiyonu": "Web isteğinde veritabanını manipüle etmeye yönelik SQL kalıpları bulundu.",
    "Web-XSS": "Web isteğinde tarayıcıda zararlı betik çalıştırmaya yönelik kalıplar bulundu.",
    "Web-DizinGezinme": "Web isteğinde sunucudaki yetkisiz dosyalara ulaşmaya yönelik yol kalıpları bulundu.",
    "Web-KomutEnjeksiyonu": "Web isteğinde sunucuda komut çalıştırmaya yönelik kalıplar bulundu.",
    "Web-TarayiciAraci": "İstek, bilinen bir otomatik zafiyet tarama aracından geldi.",
    "Web-404Patlamasi": "Kısa sürede çok sayıda bulunamayan sayfa (404) istendi; dizin taraması belirtisi.",
}

# UNSW-NB15 ve diğer veri setlerindeki saldırı türleri
CATEGORY_DESC = {
    "Generic": "Blok şifreleme gibi algoritmalara yapıya bakmadan uygulanan genel saldırılar.",
    "Exploits": "Bir yazılım veya sistemdeki bilinen bir güvenlik açığının kötüye kullanılması.",
    "Fuzzers": "Hedefe rastgele/bozuk veri göndererek çökme veya hata oluşturmaya çalışma.",
    "DoS": "Hedefin kaynaklarını tüketerek hizmet veremez hale getirme (Hizmet Engelleme).",
    "Reconnaissance": "Keşif: ağdaki cihazlar ve açık servisler hakkında bilgi toplama (tarama).",
    "Analysis": "Port taraması, spam ve HTML dosyası sızma gibi analiz amaçlı saldırılar.",
    "Backdoor": "Güvenlik mekanizmalarını atlatarak sisteme gizli erişim sağlama girişimi.",
    "Shellcode": "Bir açığı kullanmak için hedefe gönderilen küçük zararlı kod parçası.",
    "Worms": "Kendini kopyalayarak ağdaki diğer bilgisayarlara yayılan zararlı yazılım.",
    "BruteForce": "Şifreyi deneme-yanılma ile bulmaya çalışma.",
    "SQLEnjeksiyonu": "Web uygulamasının veritabanı sorgularını manipüle etme.",
    "XSS": "Web sayfasına zararlı betik yerleştirme.",
    "DizinGezinme": "Sunucudaki yetkisiz dosyalara erişmeye çalışma.",
    "KomutEnjeksiyonu": "Sunucuda yetkisiz komut çalıştırmaya çalışma.",
    "HesapEleGecirme": "Bir kullanıcı hesabına yetkisiz erişim sağlanmış olabilir.",
    "Anomali": "Ağın öğrenilmiş normal trafiğinden belirgin şekilde farklı davranış.",
    "Önleme": "Önleme modülünün aldığı bir aksiyon (IP engelleme).",
}

# Önerilen adımlar (savunma tarafı)
ADVICE = {
    "Reconnaissance": ["Kaynak IP'nin kime ait olduğunu kontrol edin (ağınızdaki bir cihaz mı?).",
                       "Gereksiz açık portları ve servisleri kapatın.",
                       "Tarama tekrarlanıyorsa IP'yi engelleyin."],
    "DoS": ["Kaynak IP'yi engelleyin.", "Etkilenen servisin çalışır durumda olduğunu kontrol edin.",
            "Saldırı sürüyorsa internet servis sağlayıcınızla iletişime geçin."],
    "BruteForce": ["Hedef hesabın şifresinin güçlü olduğundan emin olun.",
                   "Mümkünse iki adımlı doğrulamayı açın.", "Kaynak IP'yi engelleyin."],
    "HesapEleGecirme": ["İlgili hesabın şifresini hemen değiştirin.",
                        "Hesabın son oturumlarını ve yapılan işlemleri inceleyin.",
                        "Kaynak IP'yi engelleyin."],
    "Backdoor": ["Hedef cihazda bilinmeyen programlar olup olmadığını kontrol edin.",
                 "Güncel bir antivirüs taraması yapın."],
    "Exploits": ["Hedef cihazdaki yazılımların güncel olduğundan emin olun.", "Kaynak IP'yi engelleyin."],
    "Anomali": ["Akışın hangi uygulamadan geldiğini kontrol edin.",
                "Tekrarlanmıyorsa yanlış alarm olabilir; uyarıyı onaylayabilirsiniz."],
}
DEFAULT_ADVICE = ["Kaynak IP'nin size veya ağınızdaki bir cihaza ait olup olmadığını kontrol edin.",
                  "Benzer uyarılar tekrarlanıyorsa IP'yi engelleyin."]

SOURCE_LABEL = {"stream": "Simülasyon (veri seti)", "live": "Gerçek ağ", "file": "Dosya analizi",
                "log": "Log analizi", "api": "REST API"}

_VOTE_RX = re.compile(r"(kural|YZ|anomali)=([^,\s)]+)")


def parse_label(label: str | None) -> dict:
    """'kural+YZ [ensemble]: kural=PortScan, YZ=0.93, anomali=0.80 (…)' → bileşenler."""
    out = {"method": None, "model": None, "rule": None, "ai": None, "anomaly": None, "note": None}
    if not label:
        return out
    head = label.split(":", 1)[0]
    out["method"] = head.split("[")[0].strip() or None
    m = re.search(r"\[([^\]]+)\]", head)
    out["model"] = m.group(1) if m else None
    for k, v in _VOTE_RX.findall(label):
        if k == "kural":
            out["rule"] = None if v in ("0", "None") else v
        else:
            try:
                out["ai" if k == "YZ" else "anomaly"] = float(v)
            except ValueError:
                pass
    n = re.search(r"\(([^)]*)\)\s*$", label)
    out["note"] = n.group(1) if n else None
    if label.startswith("log-kural:"):
        out["method"], out["rule"] = "log kuralı", label.split(":", 1)[1].strip()
    return out


def rule_from_text(*texts: str | None) -> str | None:
    """Mesaj/ayrıntı metninden kural adını bulur (ör. 'PortScan: …')."""
    for t in texts:
        if not t:
            continue
        for name in RULE_DESC:
            if re.search(rf"\b{re.escape(name)}\b", t):
                return name
    return None
