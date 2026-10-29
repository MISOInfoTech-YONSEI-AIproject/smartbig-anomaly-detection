param([string]$OutputDir = (Join-Path $PSScriptRoot '..\figures'))
# Reproducible aggregate figures. Uses only local chart_data.json.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$chartPath = Join-Path $PSScriptRoot 'chart_data.json'
$chartSpecs = [System.IO.File]::ReadAllText($chartPath,[System.Text.Encoding]::UTF8) | ConvertFrom-Json
[System.IO.Directory]::CreateDirectory([System.IO.Path]::GetFullPath($OutputDir)) | Out-Null
foreach($spec in $chartSpecs) {
 $rowLayout = @(); $titleLayout = @(); $layoutY = 173
 foreach($group in $spec.groups) {
  $titleLayout += @{Title=$group.title;Y=$layoutY}
  $layoutY += 44
  foreach($row in $group.rows) {$rowLayout += @{Row=$row;Y=$layoutY};$layoutY+=64}
  $layoutY += 20
 }
 $axisY=$layoutY-6; $chartHeight=$layoutY+132
 $bitmap=[System.Drawing.Bitmap]::new(1440,$chartHeight)
 $graphics=[System.Drawing.Graphics]::FromImage($bitmap)
 $graphics.SmoothingMode=[System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
 $graphics.TextRenderingHint=[System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
 $graphics.Clear([System.Drawing.Color]::White)
 $titleFont=[System.Drawing.Font]::new('Malgun Gothic',26,[System.Drawing.FontStyle]::Bold)
 $groupFont=[System.Drawing.Font]::new('Malgun Gothic',18,[System.Drawing.FontStyle]::Bold)
 $bodyFont=[System.Drawing.Font]::new('Malgun Gothic',16)
 $smallFont=[System.Drawing.Font]::new('Malgun Gothic',14)
 $textBrush=[System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml('#18263B'))
 $gridPen=[System.Drawing.Pen]::new([System.Drawing.ColorTranslator]::FromHtml('#DCE2EA'),1)
 $graphics.DrawString($spec.title,$titleFont,$textBrush,40,28)
 $graphics.DrawString($spec.subtitle,$bodyFont,$textBrush,42,88)
 $axisX=340; $axisWidth=840
 foreach($tick in $spec.ticks) {
  $x=$axisX+$axisWidth*$tick/$spec.max
  $graphics.DrawLine($gridPen,[single]$x,205,[single]$x,[single]$axisY)
  $label=('{0:N0}' -f $tick)
  if($spec.percent){$label+=' %'}
  $graphics.DrawString($label,$smallFont,$textBrush,([single]$x-20),([single]$axisY+10))
 }
 foreach($title in $titleLayout){$graphics.DrawString($title.Title,$groupFont,$textBrush,42,[single]$title.Y)}
 foreach($item in $rowLayout) {
  $row=$item.Row;$y=$item.Y;$width=$axisWidth*$row.value/$spec.max
  $brush=[System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml($row.color))
  $graphics.DrawString($row.label,$bodyFont,$textBrush,45,([single]$y+2))
  $graphics.FillRectangle($brush,[single]$axisX,[single]$y,[single]$width,34)
  if($spec.percent){$valueLabel=('{0:N2}%' -f $row.value)}else{$valueLabel=('{0:N0}' -f $row.value)}
  $labelX=$axisX+$width+12
  $graphics.DrawString($valueLabel,$bodyFont,$textBrush,[single]$labelX,[single]$y)
  if($row.detail){$graphics.DrawString($row.detail,$smallFont,$textBrush,[single]$axisX,([single]$y+36))}
  $brush.Dispose()
 }
 $graphics.DrawString($spec.note,$bodyFont,$textBrush,42,([single]$axisY+66))
 $outputPath=Join-Path ([System.IO.Path]::GetFullPath($OutputDir)) $spec.file
 $bitmap.Save($outputPath,[System.Drawing.Imaging.ImageFormat]::Png)
 $graphics.Dispose();$bitmap.Dispose()
 $titleFont.Dispose();$groupFont.Dispose();$bodyFont.Dispose();$smallFont.Dispose();$textBrush.Dispose();$gridPen.Dispose()
 Write-Output $spec.file
}
