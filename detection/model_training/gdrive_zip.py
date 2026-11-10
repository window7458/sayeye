"""구글 드라이브의 큰 zip을 내려받지 않고 HTTP Range로 필요한 부분만 읽는 파일 객체 (rclone 토큰 사용)."""
import io
import json
import subprocess
import time
from pathlib import Path

import requests

RC = str(Path.home() / "AppData/Local/Microsoft/WinGet/Packages/Rclone.Rclone_Microsoft.Winget.Source_8wekyb3d8bbwe"
         "/rclone-v1.75.1-windows-amd64/rclone.exe")


def _token():
    subprocess.run([RC, "about", "gdrive:"], capture_output=True)  # 만료된 토큰 갱신
    cfg = subprocess.run([RC, "config", "dump"], capture_output=True, text=True, encoding="utf-8").stdout
    return json.loads(json.loads(cfg)["gdrive"]["token"])["access_token"]


def file_id(remote_path):
    parent, name = remote_path.rsplit("/", 1)
    out = subprocess.run([RC, "lsjson", f"gdrive:{parent}", "--files-only"], capture_output=True, text=True,
                         encoding="utf-8").stdout
    for e in json.loads(out):
        if e["Name"] == name:
            return e["ID"], e["Size"]
    raise FileNotFoundError(remote_path)


class DriveFile(io.RawIOBase):
    BLOCK = 4 << 20

    def __init__(self, remote_path):
        self.id, self.size = file_id(remote_path)
        self.tok = _token()
        self.pos = 0
        self.cache = {}
        self.bytes_read = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            s, e = i * self.BLOCK, min(self.size, (i + 1) * self.BLOCK) - 1
            for attempt in range(10):
                try:
                    r = requests.get(f"https://www.googleapis.com/drive/v3/files/{self.id}?alt=media",
                                     headers={"Authorization": f"Bearer {self.tok}", "Range": f"bytes={s}-{e}"},
                                     timeout=120)
                except requests.RequestException:
                    time.sleep(5)
                    continue
                if r.status_code == 401:
                    self.tok = _token()
                    continue
                if r.status_code in (200, 206):
                    break
                # 403/429/5xx: 드라이브 속도 제한 → 점점 길게 기다렸다 재시도
                time.sleep(min(60, 2 ** attempt))
            r.raise_for_status()
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = r.content
            self.bytes_read += len(r.content)
        return self.cache[i]

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        n = min(len(b), self.size - self.pos)
        out, got = memoryview(b), 0
        while got < n:
            i, off = divmod(self.pos, self.BLOCK)
            blk = self._block(i)
            k = min(n - got, len(blk) - off)
            out[got:got + k] = blk[off:off + k]
            got += k
            self.pos += k
        return got
