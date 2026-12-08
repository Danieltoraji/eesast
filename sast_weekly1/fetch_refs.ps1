$ErrorActionPreference = 'Stop'
$outDir = 'F:\working\eesast\sast_weekly1\refs'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$urls = @(
  'https://mp.weixin.qq.com/s/U5iznX-zT4WafEXR-vl6aQ',
  'https://mp.weixin.qq.com/s/3Pkx9RxTXIFJTbkaYSnDyw',
  'https://mp.weixin.qq.com/s/x_hDxYWa8t0Uo9WEG332xw',
  'https://mp.weixin.qq.com/s/PgpXsmZdVY-pks0AZbzkcw',
  'https://mp.weixin.qq.com/s/diDKKFgOpYS9BXNsFRAteQ',
  'https://mp.weixin.qq.com/s/DQOkilMBi4crqQs_Suua9w'
)
$ua = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'
$i = 0
foreach ($u in $urls) {
  $i++
  $file = Join-Path $outDir ("ref{0:D2}.txt" -f $i)
  try {
    $r = Invoke-WebRequest -Uri $u -UseBasicParsing -UserAgent $ua -TimeoutSec 40
    $html = [System.Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray())
  } catch {
    "ref{0:D2}: FETCH ERROR {1}" -f $i, $_.Exception.Message
    continue
  }
  $title = ''
  $m = [regex]::Match($html, '<meta property="og:title" content="([^"]*)"')
  if ($m.Success) { $title = [System.Net.WebUtility]::HtmlDecode($m.Groups[1].Value) }
  $author = ''
  $m2 = [regex]::Match($html, '<meta property="og:article:author" content="([^"]*)"')
  if ($m2.Success) { $author = [System.Net.WebUtility]::HtmlDecode($m2.Groups[1].Value) }
  $publish = ''
  $m3 = [regex]::Match($html, 'var ct = "(\d+)"')
  if ($m3.Success) { $publish = [DateTimeOffset]::FromUnixTimeSeconds([int64]$m3.Groups[1].Value).ToOffset([TimeSpan]::FromHours(8)).ToString('yyyy-MM-dd HH:mm') }

  $start = $html.IndexOf('id="js_content"')
  $body = ''
  if ($start -ge 0) {
    $end1 = $html.IndexOf('<script', $start)
    if ($end1 -lt 0) { $end1 = [Math]::Min($html.Length, $start + 400000) }
    $segment = $html.Substring($start, $end1 - $start)
    $segment = [regex]::Replace($segment, '(?is)<script.*?</script>', '')
    $segment = [regex]::Replace($segment, '(?is)<style.*?</style>', '')
    $segment = [regex]::Replace($segment, '(?i)<br\s*/?>', "`n")
    $segment = [regex]::Replace($segment, '(?i)</p>', "`n")
    $segment = [regex]::Replace($segment, '(?i)</(section|div|h1|h2|h3|h4|li|tr)>', "`n")
    $segment = [regex]::Replace($segment, '(?s)<[^>]+>', '')
    $segment = [System.Net.WebUtility]::HtmlDecode($segment)
    $segment = $segment -replace "`u{00A0}", ' '
    $segment = $segment -replace '[ \t]+', ' '
    $segment = [regex]::Replace($segment, "(\r?\n\s*){2,}", "`n`n")
    $body = $segment.Trim()
  }
  $head = "URL: $u`nTITLE: $title`nAUTHOR: $author`nPUBLISH: $publish`nCHARS: $($body.Length)`n`n"
  [System.IO.File]::WriteAllText($file, $head + $body, (New-Object System.Text.UTF8Encoding($false)))
  "ref{0:D2}: OK chars={1} title={2}" -f $i, $body.Length, $title
}
