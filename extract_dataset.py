"""Download and flatten historical OpenLigaDB results before deployment.
Run locally: python extract_dataset.py --start 2010 --end 2025
"""
import argparse
import json
import time
from pathlib import Path
import pandas as pd
import requests

BASE = 'https://api.openligadb.de/getmatchdata'
RAW = Path('data/raw')
OUT = Path('data/bundesliga_matches.csv')


def final_result(match):
    results = match.get('matchResults') or []
    # OpenLigaDB resultTypeID 2 denotes full-time in standard league match records.
    finals = [r for r in results if r.get('resultTypeID') == 2]
    if not finals:
        finals = [r for r in results if 'Endergebnis' in str(r.get('resultName', ''))]
    return finals[-1] if finals else None


def flatten(league, season, matches):
    records = []
    for m in matches:
        result = final_result(m)
        if not m.get('matchIsFinished') or not result:
            continue
        home, away = m.get('team1') or {}, m.get('team2') or {}
        if not home.get('teamName') or not away.get('teamName'):
            continue
        records.append({
            'Date': m.get('matchDateTimeUTC') or m.get('matchDateTime'),
            'League': league, 'Season': season,
            'Matchday': (m.get('group') or {}).get('groupOrderID'),
            'MatchID': m.get('matchID'),
            'HomeTeam': home.get('teamName'), 'AwayTeam': away.get('teamName'),
            'FTHG': result.get('pointsTeam1'), 'FTAG': result.get('pointsTeam2'),
            'Attendance': m.get('numberOfViewers'),
        })
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=2010)
    parser.add_argument('--end', type=int, default=2025)
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for league in ('bl1', 'bl2'):
        for season in range(args.start, args.end + 1):
            path = RAW / f'{league}_{season}.json'
            if path.exists():
                matches = json.loads(path.read_text(encoding='utf-8'))
            else:
                url = f'{BASE}/{league}/{season}'
                try:
                    response = requests.get(url, timeout=40, headers={'User-Agent': 'BundesligaCapstone/1.0'})
                    response.raise_for_status()
                    matches = response.json()
                    if not isinstance(matches, list):
                        raise ValueError('Expected a list of matches')
                    path.write_text(json.dumps(matches, ensure_ascii=False), encoding='utf-8')
                except (requests.RequestException, ValueError) as exc:
                    print(f'FAILED {league} {season}: {exc}')
                    continue
                finally:
                    time.sleep(1.2)
            finished = sum(bool(m.get('matchIsFinished')) for m in matches)
            print(f'{league} {season}: {len(matches)} fixtures, {finished} finished; complete={len(matches)==306 and finished==306}')
            all_rows.extend(flatten(league, season, matches))
    if not all_rows:
        raise RuntimeError('No match records available. Check network and API responses.')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_rows).drop_duplicates(subset=['MatchID'])
    df.to_csv(OUT, index=False)
    print(f'Saved {len(df)} real completed matches to {OUT}')

if __name__ == '__main__':
    main()
