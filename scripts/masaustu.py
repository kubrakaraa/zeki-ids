"""Zeki IDS'i Windows masaüstü uygulaması olarak kurar / kaldırır.

    python -m scripts.masaustu kur       → masaüstü simgesi + açılışta otomatik başlatma
    python -m scripts.masaustu kaldir    → hepsini geri alır

Kurulum şunları yapar (yönetici izni GEREKMEZ):
  1. ZekiIDS_Arkaplan.vbs : sunucuyu konsol penceresi olmadan (pythonw) başlatır.
  2. ZekiIDS_Ac.vbs       : sunucu çalışmıyorsa başlatır, hazır olunca arayüzü
                            adres çubuğu olmayan uygulama penceresinde (Edge --app) açar.
  3. Başlangıç klasörüne kısayol → Windows'a giriş yapılınca sistem arka planda başlar.
  4. Masaüstüne ve Başlat menüsüne "Zeki IDS" kısayolu (kalkan simgeli).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "Zeki IDS"
BG_VBS = ROOT / "ZekiIDS_Arkaplan.vbs"
OPEN_VBS = ROOT / "ZekiIDS_Ac.vbs"
ICON = ROOT / "data" / "zeki-ids.ico"


def _ps(cmd: str) -> str:
    """PowerShell komutu çalıştırır ve çıktısını döndürür."""
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", cmd],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "PowerShell hatası")
    return r.stdout.strip()


def special_folder(name: str) -> Path:
    """Desktop / Startup / Programs klasörü (OneDrive yönlendirmesi dahil doğru yol)."""
    return Path(_ps(f"[Environment]::GetFolderPath('{name}')"))


def make_icon(path: Path = ICON) -> Path:
    from ids.icon import draw, ensure_png
    path.parent.mkdir(parents=True, exist_ok=True)
    draw(256).save(path, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    ensure_png(path.with_suffix(".png"))
    return path


def write_scripts(root: Path = ROOT) -> tuple[Path, Path]:
    pyw = root / ".venv" / "Scripts" / "pythonw.exe"
    run = root / "run.py"
    bg = f'''' Zeki IDS — sunucuyu konsol penceresi olmadan arka planda başlatır
Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = "{root}"
sh.Run """{pyw}"" ""{run}""", 0, False
'''
    op = f'''' Zeki IDS — arayüzü uygulama penceresinde açar (gerekirse sunucuyu başlatır)
Set sh = CreateObject("WScript.Shell")
url = "http://127.0.0.1:5000/"
If Not SunucuHazir() Then
  sh.Run "wscript.exe ""{root / BG_VBS.name}""", 0, False
  For i = 1 To 120
    WScript.Sleep 1000
    If SunucuHazir() Then Exit For
  Next
End If
On Error Resume Next
sh.Run "msedge --app=" & url & " --window-size=1400,900", 1, False
If Err.Number <> 0 Then
  Err.Clear
  sh.Run url, 1, False
End If

Function SunucuHazir()
  On Error Resume Next
  Dim x
  Set x = CreateObject("MSXML2.ServerXMLHTTP.6.0")
  x.setTimeouts 1000, 1000, 1000, 2000
  x.Open "GET", url & "giris", False
  x.Send
  SunucuHazir = (Err.Number = 0 And x.Status = 200)
End Function
'''
    bg_path, op_path = root / BG_VBS.name, root / OPEN_VBS.name
    # wscript Türkçe karakterli yolları ancak UTF-16 (BOM'lu) dosyada doğru okur
    bg_path.write_text(bg.replace("\n", "\r\n"), encoding="utf-16")
    op_path.write_text(op.replace("\n", "\r\n"), encoding="utf-16")
    return bg_path, op_path


def make_shortcut(lnk: Path, target_vbs: Path, icon: Path, desc: str):
    lnk.parent.mkdir(parents=True, exist_ok=True)
    q = lambda p: str(p).replace("'", "''")  # noqa: E731
    _ps("$s=(New-Object -ComObject WScript.Shell).CreateShortcut('" + q(lnk) + "');"
        "$s.TargetPath='wscript.exe';"
        "$s.Arguments='\"" + q(target_vbs) + "\"';"
        "$s.WorkingDirectory='" + q(ROOT) + "';"
        "$s.IconLocation='" + q(icon) + ",0';"
        "$s.Description='" + q(desc) + "';"
        "$s.Save()")


def shortcut_paths() -> dict[str, Path]:
    return {
        "masaustu": special_folder("Desktop") / f"{NAME}.lnk",
        "baslat_menusu": special_folder("Programs") / f"{NAME}.lnk",
        "acilis": special_folder("Startup") / f"{NAME} (arka plan).lnk",
    }


def install(autostart: bool = True):
    if os.name != "nt":
        sys.exit("Bu kurulum yalnızca Windows içindir.")
    if not (ROOT / ".venv" / "Scripts" / "pythonw.exe").exists():
        sys.exit("'.venv' bulunamadı. Önce kurulumu yapın (1_KURULUM.bat).")
    icon = make_icon()
    bg, op = write_scripts()
    paths = shortcut_paths()
    make_shortcut(paths["masaustu"], op, icon, "Zeki Saldırı Tespit ve Önleme Sistemi")
    make_shortcut(paths["baslat_menusu"], op, icon, "Zeki Saldırı Tespit ve Önleme Sistemi")
    print(f"✓ Masaüstü kısayolu : {paths['masaustu']}")
    print(f"✓ Başlat menüsü     : {paths['baslat_menusu']}")
    if autostart:
        make_shortcut(paths["acilis"], bg, icon, "Zeki IDS arka plan hizmeti")
        print(f"✓ Açılışta başlatma : {paths['acilis']}")
    print("\nKurulum tamam. Masaüstündeki 'Zeki IDS' simgesine çift tıklayın.")
    print("Canlı izlemenin de otomatik başlaması için: Canlı Ağ sayfası → "
          "'Uygulama açılınca izlemeyi otomatik başlat' kutusunu işaretleyin.")


def uninstall():
    if os.name != "nt":
        sys.exit("Bu işlem yalnızca Windows içindir.")
    for name, p in shortcut_paths().items():
        if p.exists():
            p.unlink()
            print(f"✓ Silindi: {p}")
    for p in (ROOT / BG_VBS.name, ROOT / OPEN_VBS.name):
        if p.exists():
            p.unlink()
    print("Kaldırıldı. (Proje dosyalarınız ve veritabanı yerinde duruyor.)")
    print("Arka planda çalışan sunucuyu kapatmak için: taskkill /F /IM pythonw.exe")


def main():
    ap = argparse.ArgumentParser(description="Zeki IDS masaüstü kurulumu")
    ap.add_argument("islem", choices=["kur", "kaldir"])
    ap.add_argument("--acilista-baslatma", action="store_true",
                    help="Windows açılışında otomatik başlatmayı ekleme")
    a = ap.parse_args()
    if a.islem == "kur":
        install(autostart=not a.acilista_baslatma)
    else:
        uninstall()


if __name__ == "__main__":
    main()
