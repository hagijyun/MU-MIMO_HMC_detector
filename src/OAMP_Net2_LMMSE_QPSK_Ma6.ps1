# OAMP_Net2_LMMSE_QPSK_Ma6.ps1


$train_flags = @("--train", "")
# $train_flags = @("")
$mod_types = @("QPSK")
# $mod_types = @("QPSK", "16QAM")
# 変調方式ごとに異なる SNR の範囲を定義
$snrdb_values = @{
    "QPSK"  = (11..19)		# (0..20)								# 0 から 20 まで 1 刻み
    "16QAM" = (15..30)		# (0, 5, 10, 15, 20)		# 任意の値
    "64QAM" = (21..30)		# 21 から 30 まで 1 刻み
}

foreach ($train in $train_flags) {
	foreach ($mod in $mod_types) {
  	foreach ($snr in $snrdb_values[$mod]) {
			$result = python OAMP_Net2_LMMSE_QPSK_Ma6.py --snrdb $snr --mod_type $mod $train 2>&1
			$result | ForEach-Object {
      	# コンソールにはすべて表示
        $_
        # ログには「SNR」を含む行のみ追加
        if ($_ -match "SNR") {
        	$_ | Out-File -Append -FilePath uncodedBER_log.txt
        }
			}
		}
	}
}
