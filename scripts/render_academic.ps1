param([string]$Folder, [switch]$SlidesOnly, [switch]$WordOnly)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Deliverables = if ($Folder) { (Resolve-Path -LiteralPath $Folder).Path } else { Join-Path $Root 'deliverables' }
$QA = if ($Folder) { Join-Path $Deliverables 'rendered' } else { Join-Path $Root '.cache\academic\rendered' }
New-Item -ItemType Directory -Force -Path $QA | Out-Null
$WordPath = Join-Path $Deliverables 'AgroVision_AI_Report.docx'
$PdfPath = Join-Path $Deliverables 'AgroVision_AI_Report.pdf'
$PptxPath = Join-Path $Deliverables 'AgroVision_AI_Presentation.pptx'
$Missing = [Type]::Missing

if (-not $SlidesOnly) {
    $Word = New-Object -ComObject Word.Application
    $Doc = $null
    try {
        $Word.DisplayAlerts = 0
        $Documents = @{
            'AgroVision_AI_Report' = $PdfPath
            'AgroVision_AI_Quick_Revision' = (Join-Path $Deliverables 'AgroVision_AI_Quick_Revision.pdf')
            'AgroVision_AI_Viva_Preparation' = (Join-Path $QA 'viva-review.pdf')
        }
        foreach ($Name in $Documents.Keys) {
            $Source = Join-Path $Deliverables "$Name.docx"
            if (-not (Test-Path -LiteralPath $Source)) { continue }
            $Doc = $Word.Documents.Open($Source, $false, $false, $false, $Missing, $Missing, $Missing, $Missing,
                $Missing, $Missing, $Missing, $false)
            if ($Doc.TablesOfContents.Count) {
                foreach ($Contents in $Doc.TablesOfContents) { $Contents.Update() }
                $Doc.Repaginate()
                foreach ($Contents in $Doc.TablesOfContents) { $Contents.UpdatePageNumbers() }
                $Doc.Save()
            }
            $Doc.Repaginate()
            $Doc.ExportAsFixedFormat($Documents[$Name], 17)
            Write-Output ("{0} rendered to {1} pages" -f $Name, $Doc.ComputeStatistics(2))
            $Doc.Close(0)
            $Doc = $null
        }
    } finally {
        if ($Doc) { $Doc.Close(0) }
        $Word.Quit(0)
    }
}

if ($WordOnly) { return }
$Ppt = New-Object -ComObject PowerPoint.Application
$Deck = $null
try {
    $Deck = $Ppt.Presentations.Open($PptxPath, -1, 0, 0)
    $Deck.Export($QA, 'PNG', 1440, 810)
    Write-Output ("PowerPoint rendered {0} slides" -f $Deck.Slides.Count)
} finally {
    if ($Deck) { $Deck.Close() }
    [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($Ppt)
}
