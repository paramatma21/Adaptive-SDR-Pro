"""File integrity, local Python dependencies and optional attached USRP check. NO RF."""
import hashlib, sys, pathlib, os
BASE=pathlib.Path(__file__).resolve().parent

def main():
    errors=[]
    man=BASE/'FILES_SHA256.txt'
    for line in man.read_text(encoding='utf-8').splitlines():
        if not line or line.startswith('#'):continue
        value,relative=line.split('  ',1)
        p=BASE / relative
        if not p.is_file(): print('MISSING:',relative);errors.append(relative);continue
        raw=p.read_bytes()
        got=hashlib.sha256(raw).hexdigest()
        # Git on Windows may rewrite line endings; that is not corruption.
        for alt in (raw.replace(b'\r\n',b'\n'), raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')):
            if got!=value and hashlib.sha256(alt).hexdigest()==value: got=value
        if got!=value:print('MISMATCH:',relative);errors.append(relative)
    if not errors:print('PASS: all source and reference hashes match')
    else:print('FAILED file hashes:',len(errors))
    # Required role-specific source presence (no import side-effects).
    essential=['asdr_mm_modem.py','asdr_mm_protocol.py','asdr_mm_link.py',
               'asdr_mm_radio.py','asdr_mm_capture_direct.py','asdr_identity.py',
               'demo_support.py','pilot_spec.py','adaptive_sdr_transmitter_live.py',
               'HARDWARE_TEST_PLAN.txt', 'START_SDR.bat', 'START_SDR.ps1']
    essential += ['TX_GUI.py','asdr_mm_tx.py','asdr_mm_ai.py','asdr_ai_model.py','asdr_ai_model.json'] if (BASE/'TX_GUI.py').is_file() else ['RX_GUI.py','asdr_mm_rx.py']
    for name in essential:
        if not (BASE/name).is_file():
            print('MISSING essential project file:', name)
            errors.append(name)
    # Parse every bundled Python source file before attempting runtime imports.
    import ast
    for src in sorted(BASE.glob('*.py')):
        try: ast.parse(src.read_text(encoding='utf-8-sig'), filename=src.name)
        except (SyntaxError, UnicodeError) as exc:
            print('PYTHON SOURCE ERROR:', src.name, exc)
            errors.append(src.name)
    try:
        import tkinter, numpy, scipy
        from gnuradio import gr, uhd
        import asdr_mm_modem, asdr_mm_protocol, asdr_mm_link, asdr_mm_radio, asdr_identity, demo_support
        if (BASE/'asdr_mm_tx.py').is_file():
            import asdr_mm_ai, asdr_ai_model
        print('PASS: GNU Radio + UHD Python bindings + all SDR project imports')
        print('Python:',sys.executable, sys.version.split()[0])
        version_fn=getattr(gr,'version',None)
        print('GNU Radio:',version_fn() if callable(version_fn) else str(version_fn or 'installed'))
    except Exception as exc:
        print('FAILED runtime import:',str(exc));errors.append(str(exc))
    if errors:return 1
    print('READY FOR HARDWARE DETECTION; no hardware was used during this check.')
    return 0
if __name__=='__main__':sys.exit(main())
