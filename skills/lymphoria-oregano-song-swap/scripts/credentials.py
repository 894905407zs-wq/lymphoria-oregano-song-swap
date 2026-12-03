"""Hidden key entry into native OS credential storage; no plaintext fallback."""
import argparse
import getpass
import hmac
import os
import subprocess
import sys
import warnings

PROVIDERS = {
    'gemini': {'service': 'com.google.gemini.api-key', 'account': 'gemini-api',
               'env': ('GEMINI_API_KEY', 'GOOGLE_API_KEY'), 'label': 'Gemini'},
    'aiberm': {'service': 'codex-video-analysis-aiberm', 'account': 'api-key',
               'env': ('AIBERM_API_KEY',), 'label': 'Aiberm'},
    'apimart': {'service': 'local.apimart.api-key', 'account': 'apimart-api',
                'env': ('APIMART_API_KEY',), 'label': 'APIMART'},
}
REQUIRED_PROVIDERS = ('gemini', 'apimart')


class CredentialError(RuntimeError):
    pass


def native_backend():
    # Never select configurable third-party plaintext keyrings.
    if sys.platform == 'darwin':
        from keyring.backends.macOS import Keyring
        return Keyring()
    if sys.platform == 'win32':
        from keyring.backends.Windows import WinVaultKeyring
        return WinVaultKeyring()
    if sys.platform.startswith('linux'):
        from keyring.backends.SecretService import Keyring
        return Keyring()
    raise CredentialError('This OS has no supported native credential backend')


def read_saved(provider='gemini'):
    item = PROVIDERS[provider]
    for name in item['env']:
        value = os.environ.get(name, '').strip()
        if value:
            return value
    try:
        if sys.platform == 'darwin':
            # macOS may need several seconds to unlock/authorize Keychain access,
            # especially on the first read from a newly opened Terminal window.
            result = subprocess.run(['security', 'find-generic-password', '-s', item['service'], '-a', item['account'], '-w'],
                                    capture_output=True, text=True, timeout=30)
            return result.stdout.strip() if result.returncode == 0 else None
        return native_backend().get_password(item['service'], item['account'])
    except Exception:
        return None


def hidden_input(label):
    if not sys.stdin.isatty():
        raise CredentialError('Open an interactive terminal for hidden entry; never paste keys into chat or command arguments')
    try:
        # getpass otherwise warns then falls back to visible input.
        with warnings.catch_warnings():
            warnings.simplefilter('error', getpass.GetPassWarning)
            value = getpass.getpass(f'{label} API key (hidden): ').strip()
    except (getpass.GetPassWarning, EOFError) as exc:
        raise CredentialError('Secure hidden input unavailable; no visible-input fallback was used') from exc
    if not value or any(character.isspace() for character in value):
        raise CredentialError('Key must be non-empty and contain no whitespace')
    return value


def configure_provider(provider, *, replace=False, non_interactive=False):
    item = PROVIDERS[provider]
    if not replace and read_saved(provider):
        print(f"{item['label']}: existing credential retained (value hidden).", flush=True)
        return 'existing'
    if non_interactive:
        raise CredentialError(f"{item['label']} is not configured; run setup in your own interactive terminal")
    try:
        backend = native_backend()
        existing = backend.get_password(item['service'], item['account'])
    except Exception as exc:
        raise CredentialError('Native credential storage is unavailable or locked. Unlock the OS store; Linux requires a desktop Secret Service. No plaintext fallback was written') from exc
    if existing and not replace:
        print(f"{item['label']}: existing credential retained (value hidden).", flush=True)
        return 'existing'
    value = hidden_input(item['label'])
    try:
        backend.set_password(item['service'], item['account'], value)
        saved = backend.get_password(item['service'], item['account'])
        if not isinstance(saved, str) or not hmac.compare_digest(saved.encode(), value.encode()):
            raise CredentialError('Native storage did not verify the saved key')
    except Exception as exc:
        raise CredentialError('Could not save and verify the key in the native OS store; no plaintext fallback was written') from exc
    finally:
        value = None
    print(f"{item['label']}: saved securely in this user's OS credential store.", flush=True)
    return 'saved'


def configure_all(*, non_interactive=False):
    return {provider: configure_provider(provider, non_interactive=non_interactive) for provider in REQUIRED_PROVIDERS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['set', 'status'])
    parser.add_argument('provider', nargs='?', choices=[*PROVIDERS, 'all'], default='gemini')
    parser.add_argument('--replace', action='store_true', help='Explicitly replace an existing key using hidden input')
    parser.add_argument('--non-interactive', action='store_true')
    args = parser.parse_args(argv)
    # "all" means every credential required by the default production path.
    # This independent timecode edition needs official Google for detection,
    # Aiberm for reverse/audio, and APIMART for Mini/Suno.
    providers = list(REQUIRED_PROVIDERS) if args.provider == 'all' else [args.provider]
    if args.action == 'status':
        present = {provider: bool(read_saved(provider)) for provider in providers}
        for provider, available in present.items():
            print(f"{PROVIDERS[provider]['label']}: " + ('credential available (value hidden).' if available else 'not configured.'))
        return 0 if all(present.values()) else 1
    try:
        for provider in providers:
            configure_provider(provider, replace=args.replace, non_interactive=args.non_interactive)
        return 0
    except CredentialError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
