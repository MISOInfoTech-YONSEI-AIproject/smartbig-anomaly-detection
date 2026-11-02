param([string]$Root = $PSScriptRoot)
Add-Type -AssemblyName System.Drawing
$rows=Import-Csv -LiteralPath (Join-Path $Root 'examples/signal_examples.csv') -Encoding UTF8
$bitmap=[System.Drawing.Bitmap]::new(1440,1140)
$g=[System.Drawing.Graphics]::FromImage($bitmap)
$g.SmoothingMode=[System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$g.TextRenderingHint=[System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
$g.Clear([System.Drawing.Color]::White)
$title=[System.Drawing.Font]::new('Malgun Gothic',23,[System.Drawing.FontStyle]::Bold)
$font=[System.Drawing.Font]::new('Malgun Gothic',14)
$ink=[System.Drawing.Brushes]::Black
$g.DrawString('원본과 두 가지 과거 방향 추세 처리',$title,$ink,40,25)
$g.DrawString('채널의 심박/호흡 대응 및 단위 미확정 · 필터값은 추세 확인용이며 진단값이 아닙니다.',$font,$ink,42,80)
$fields=@('raw_value','smoothed','online_trend','historical_baseline')
$names=@('원본','엄격 경로','초기 추정 포함','과거 기준선')
$colors=@('#8793A3','#285F97','#B47A21','#408252')
for($j=0;$j -lt 4;$j++){
 $brush=[System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml($colors[$j]))
 $g.FillRectangle($brush,45+270*$j,125,25,10)
 $g.DrawString($names[$j],$font,$ink,82+270*$j,116)
}
$panel=0
foreach($channel in @('gateway_channel_1','gateway_channel_3','motion')){
 $data=@($rows | Where-Object {$_.output_channel -eq $channel})
 if($data.Count -lt 2){continue}
 $top=195+300*$panel;$left=130;$width=1200;$height=200
 $values=@($data | ForEach-Object {[double]$_.raw_value})
 $lo=($values|Measure-Object -Minimum).Minimum;$hi=($values|Measure-Object -Maximum).Maximum
 $padding=[Math]::Max(($hi-$lo)*0.12,0.01);$lo-=$padding;$hi+=$padding
 $g.DrawString(($channel+' / 실제 연속 관측 '+$data.Count+'개'),$font,$ink,45,$top-35)
 $grid=[System.Drawing.Pen]::new([System.Drawing.Color]::LightGray,1)
 for($tick=0;$tick -le 4;$tick++){
  $y=$top+$height-$height*$tick/4
  $g.DrawLine($grid,$left,[single]$y,$left+$width,[single]$y)
  $g.DrawString(('{0:0.##}' -f ($lo+($hi-$lo)*$tick/4)),$font,$ink,40,[single]$y-12)
 }
 for($j=0;$j -lt 4;$j++){
  $pen=[System.Drawing.Pen]::new([System.Drawing.ColorTranslator]::FromHtml($colors[$j]),2)
  if($j -eq 3){$pen.DashStyle=[System.Drawing.Drawing2D.DashStyle]::Dash}
  $prev=$null
  for($i=0;$i -lt $data.Count;$i++){
   $text=$data[$i].($fields[$j])
   if([string]::IsNullOrWhiteSpace($text)){$prev=$null;continue}
   $v=[double]::Parse($text,[System.Globalization.CultureInfo]::InvariantCulture)
   $point=[System.Drawing.PointF]::new(($left+$width*$i/($data.Count-1)),($top+$height-$height*($v-$lo)/($hi-$lo)))
   if($null -ne $prev){$g.DrawLine($pen,$prev,$point)}
   $prev=$point
  }
  $pen.Dispose()
 }
 $g.DrawString('0분',$font,$ink,$left,$top+$height+12)
 $g.DrawString((($data.Count-1).ToString()+'분'),$font,$ink,$left+$width-55,$top+$height+12)
 $panel++
}
$g.DrawString('결측 보간 없음 · 초기 추정은 별도 표시 · 각 채널의 실제 유효 연속 구간 예시',$font,$ink,42,1090)
$bitmap.Save((Join-Path $Root 'examples/signal_processing.png'),[System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose();$bitmap.Dispose()
