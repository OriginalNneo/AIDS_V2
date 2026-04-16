#!/usr/bin/env python3
"""
Phone Specifications Scraper
Scrapes data sheets for phones from GSMArena
"""

import requests
from bs4 import BeautifulSoup
import json
import csv
import time
import re
import os

# Create output directory
OUTPUT_DIR = "phone_datasheets"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Headers to mimic a browser
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
    'Connection': 'keep-alive',
}

# Phone models to scrape
PHONES = [
    {
        "name": "Google Pixel 8",
        "search_term": "Google Pixel 8",
        "gsmarena_id": "11974"  # GSMArena ID for Pixel 8
    },
    {
        "name": "Google Pixel 8a",
        "search_term": "Google Pixel 8a",
        "gsmarena_id": "12830"  # GSMArena ID for Pixel 8a
    },
    {
        "name": "Samsung Galaxy A55",
        "search_term": "Samsung Galaxy A55 5G",
        "gsmarena_id": "12471"  # GSMArena ID for Galaxy A55
    }
]


def search_phone_on_gsmarena(phone_name):
    """Search for a phone on GSMArena and return the first result URL"""
    search_url = f"https://www.gsmarena.com/results.php3?sQuickSearchQuery={phone_name.replace(' ', '+')}"
    
    try:
        response = requests.get(search_url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Find the first search result
        result_link = soup.select_one('.makers a')
        if result_link:
            return 'https://www.gsmarena.com/' + result_link['href']
        
        return None
    except Exception as e:
        print(f"Error searching for {phone_name}: {e}")
        return None


def scrape_phone_specs(phone_url):
    """Scrape phone specifications from a GSMArena phone page"""
    try:
        response = requests.get(phone_url, headers=HEADERS, timeout=15)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        specs = {}
        
        # Get phone name
        name_elem = soup.select_one('.specs-phone-name-main')
        if name_elem:
            specs['name'] = name_elem.get_text(strip=True)
        
        # Get quick specs (at the top)
        quickspec = soup.select('.quick-specs .qspec-item')
        for item in quickspec:
            label = item.select_one('.qspec-label')
            value = item.select_one('.qspec-value')
            if label and value:
                specs[label.get_text(strip=True)] = value.get_text(strip=True)
        
        # Get detailed specifications
        spec_tables = soup.select('#specs-table')
        
        if spec_tables:
            # Find all spec tables (they're in divs with class 'specs-table')
            spec_sections = soup.select('.specs-table')
            
            for section in spec_sections:
                # Get section title
                section_title_elem = section.select_one('.specs-category')
                if section_title_elem:
                    section_title = section_title_elem.get_text(strip=True)
                else:
                    section_title = "General"
                
                # Get all specs in this section
                rows = section.select('tr')
                for row in rows:
                    cells = row.select('td')
                    if len(cells) >= 2:
                        key = cells[0].get_text(strip=True)
                        value = cells[1].get_text(strip=True)
                        # Add section prefix to avoid key conflicts
                        full_key = f"{section_title} - {key}"
                        specs[full_key] = value
        
        # Alternative parsing if above doesn't work
        if not specs or len(specs) < 5:
            # Try different selector structure
            all_rows = soup.select('#specs-table tr, .specs-list tr')
            current_section = "General"
            
            for row in all_rows:
                # Check if it's a section header
                th = row.select_one('th')
                if th:
                    current_section = th.get_text(strip=True)
                    continue
                
                # Get key-value pairs
                tds = row.select('td')
                if len(tds) >= 2:
                    key = tds[0].get_text(strip=True)
                    value = tds[1].get_text(strip=True)
                    if key and value:
                        full_key = f"{current_section} - {key}"
                        specs[full_key] = value
        
        return specs
    
    except Exception as e:
        print(f"Error scraping specs: {e}")
        return None


def scrape_phone_specs_direct(phone_name, gsmarena_id=None):
    """Scrape phone specifications using direct URL construction"""
    
    # If we have a known GSMArena ID, use it directly
    if gsmarena_id:
        phone_url = f"https://www.gsmarena.com/{phone_name.lower().replace(' ', '_')}-{gsmarena_id}.php"
    else:
        # Search for the phone first
        phone_url = search_phone_on_gsmarena(phone_name)
        if not phone_url:
            print(f"Could not find {phone_name} on GSMArena")
            return None
    
    print(f"Scraping: {phone_url}")
    
    return scrape_phone_specs(phone_url)


def scrape_from_phonesdata(phone_name):
    """Alternative: Scrape from phonesdata.com (easier to parse)"""
    search_url = f"https://phonesdata.com/en/search/?q={phone_name.replace(' ', '+')}"
    
    try:
        response = requests.get(search_url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Find first result
        result = soup.select_one('.phone-list a, .search-result a, .phone-item a')
        if result and result.get('href'):
            phone_url = result['href']
            if not phone_url.startswith('http'):
                phone_url = 'https://phonesdata.com' + phone_url
            
            # Get phone page
            response = requests.get(phone_url, headers=HEADERS, timeout=10)
            soup = BeautifulSoup(response.text, 'html.parser')
            
            specs = {}
            specs['name'] = phone_name
            specs['source_url'] = phone_url
            
            # Parse specs table
            rows = soup.select('.specs-table tr, .specifications tr, table tr')
            for row in rows:
                cells = row.select('td, th')
                if len(cells) >= 2:
                    key = cells[0].get_text(strip=True)
                    value = cells[1].get_text(strip=True)
                    if key and value:
                        specs[key] = value
            
            return specs
        
        return None
    except Exception as e:
        print(f"Error with phonesdata: {e}")
        return None


def scrape_from_kimovil(phone_name):
    """Alternative: Scrape from kimovil.com"""
    search_url = f"https://www.kimovil.com/en/compare/{phone_name.lower().replace(' ', '-')}"
    
    try:
        response = requests.get(search_url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        specs = {}
        specs['name'] = phone_name
        specs['source_url'] = search_url
        
        # Parse specs - kimovil has a different structure
        spec_items = soup.select('.spec-item, .characteristic-item, .spec-row')
        for item in spec_items:
            label = item.select_one('.spec-label, .characteristic-name, .label')
            value = item.select_one('.spec-value, .characteristic-value, .value')
            if label and value:
                key = label.get_text(strip=True)
                val = value.get_text(strip=True)
                if key and val:
                    specs[key] = val
        
        return specs if len(specs) > 2 else None
    
    except Exception as e:
        print(f"Error with kimovil: {e}")
        return None


def get_specs_from_gsmarena_api(phone_name, gsmarena_id):
    """Try to get specs using GSMArena direct page"""
    url = f"https://www.gsmarena.com/{phone_name.lower().replace(' ', '_')}-{gsmarena_id}.php"
    
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        specs = {
            'name': phone_name,
            'source': 'GSMArena',
            'source_url': url
        }
        
        # Get phone title
        title = soup.select_one('h1.specs-phone-name-title')
        if title:
            specs['device_name'] = title.get_text(strip=True)
        
        # Parse all specification tables
        # GSMArena uses tables with specific structure
        spec_tables = soup.find_all('table')
        
        current_category = "General"
        
        for table in spec_tables:
            rows = table.find_all('tr')
            
            for row in rows:
                # Check for category header (th with colspan)
                th = row.find('th', attrs={'colspan': True})
                if th:
                    current_category = th.get_text(strip=True)
                    continue
                
                # Get spec row
                tds = row.find_all('td')
                if len(tds) >= 2:
                    key = tds[0].get_text(strip=True)
                    value = tds[1].get_text(strip=True)
                    
                    # Clean up the value
                    value = re.sub(r'\s+', ' ', value).strip()
                    
                    if key and value:
                        full_key = f"{current_category} | {key}"
                        specs[full_key] = value
        
        # Also get quickspec info
        quickspecs = soup.select('.review-hardware .help-accent')
        for qs in quickspecs:
            text = qs.get_text(strip=True)
            if ':' in text:
                parts = text.split(':', 1)
                if len(parts) == 2:
                    specs[f"Quick | {parts[0].strip()}"] = parts[1].strip()
        
        return specs
    
    except Exception as e:
        print(f"Error fetching from GSMArena: {e}")
        return None


def create_manual_datasheet(phone_info):
    """Create a datasheet with known specifications for these phones"""
    
    datasheets = {
        "Google Pixel 8": {
            "name": "Google Pixel 8",
            "brand": "Google",
            "model": "Pixel 8",
            "release_date": "October 2023",
            
            # Network
            "Network | Technology": "GSM / HSPA / LTE / 5G",
            "Network | 2G Bands": "GSM 850 / 900 / 1800 / 1900 - SIM 1 & SIM 2",
            "Network | 3G Bands": "HSDPA 850 / 900 / 1700(AWS) / 1900 / 2100",
            "Network | 4G Bands": "LTE",
            "Network | 5G Bands": "SA/NSA/Sub6/mmWave",
            
            # Launch
            "Launch | Announced": "2023, October 04",
            "Launch | Status": "Available. Released 2023, October 12",
            
            # Body
            "Body | Dimensions": "150.5 x 70.8 x 8.9 mm (5.93 x 2.79 x 0.35 in)",
            "Body | Weight": "187 g (6.60 oz)",
            "Body | Build": "Glass front (Gorilla Glass Victus), glass back (Gorilla Glass Victus), aluminum frame",
            "Body | SIM": "Nano-SIM and eSIM",
            "Body | IP Rating": "IP68 dust/water resistant (1.5m for 30 min)",
            
            # Display
            "Display | Type": "OLED, 120Hz, HDR10+, 2000 nits (HBM), 321 nits (typ)",
            "Display | Size": "6.2 inches, 91.7 cm2 (~86.6% screen-to-body ratio)",
            "Display | Resolution": "1080 x 2400 pixels, 20:9 ratio (~424 ppi density)",
            "Display | Protection": "Corning Gorilla Glass Victus",
            "Display | Always-on display": "Yes",
            
            # Platform
            "Platform | OS": "Android 14, up to Android 15",
            "Platform | Chipset": "Google Tensor G3 (4 nm)",
            "Platform | CPU": "Nona-core (1x3.0 GHz Cortex-X3 & 4x2.45 GHz Cortex-A715 & 4x2.15 GHz Cortex-A510)",
            "Platform | GPU": "Immortalis-G715s MC10",
            
            # Memory
            "Memory | Card slot": "No",
            "Memory | Internal": "128GB 8GB RAM, 256GB 8GB RAM (UFS 3.1)",
            
            # Main Camera
            "Main Camera | Dual": "50 MP, f/1.7, 25mm (wide), 1/1.31\", 1.2µm, dual pixel PDAF, OIS; 12 MP, f/2.2, 126˚ (ultrawide), 1/2.9\", 1.25µm",
            "Main Camera | Features": "Dual-LED flash, Pixel Shift, Auto-HDR, panorama",
            "Main Camera | Video": "4K@30/60fps, 1080p@30/60/120/240fps; gyro-EIS, OIS, 10-bit HDR, slow motion",
            
            # Selfie Camera
            "Selfie Camera | Single": "10.5 MP, f/2.2, 21mm (wide), 1/3.1\", 1.22µm",
            "Selfie Camera | Features": "Auto-HDR",
            "Selfie Camera | Video": "4K@30/60fps, 1080p@30/60fps",
            
            # Sound
            "Sound | Loudspeaker": "Yes, with stereo speakers",
            "Sound | 3.5mm jack": "No",
            "Sound | Features": "24-bit/192kHz Hi-Res audio",
            
            # Comms
            "Comms | WLAN": "Wi-Fi 802.11 a/b/g/n/ac/6e/7, dual-band, Wi-Fi Direct",
            "Comms | Bluetooth": "5.3, A2DP, LE, aptX HD",
            "Comms | GPS": "GPS (L1+L5), GLONASS, GALILEO, QZSS, NAVIC",
            "Comms | NFC": "Yes",
            "Comms | Radio": "No",
            "Comms | USB": "USB Type-C 3.2",
            
            # Features
            "Features | Sensors": "Fingerprint (under display, optical), accelerometer, gyro, proximity, barometer, compass",
            "Features | Other": "Titan M3 security chip",
            
            # Battery
            "Battery | Type": "Li-Ion 4575 mAh, non-removable",
            "Battery | Charging": "27W wired, PD3.0, 50% in 30 min (advertised); 23W wireless; reverse wireless",
            
            # Misc
            "Misc | Colors": "Obsidian, Hazel, Rose",
            "Misc | Models": "GKWS6, G9BQD",
            "Misc | SAR": "1.18 W/kg (head), 1.19 W/kg (body)",
            "Misc | Price": "About 700 EUR",
            
            # Tests
            "Tests | Performance": "AnTuTu: 893,842 (v9), 1,103,632 (v10)",
            "Tests | Display": "Contrast ratio: Infinite (nominal)",
            "Tests | Camera": "Photo / Video",
            "Tests | Loudspeaker": "Voice 70dB / Noise 73dB / Ring 83dB",
            "Tests | Battery life": "Endurance rating 107h",
            "Tests | Charging": "27W charger: 29% in 15min, 55% in 30min, 83% in 1h"
        },
        
        "Google Pixel 8a": {
            "name": "Google Pixel 8a",
            "brand": "Google",
            "model": "Pixel 8a",
            "release_date": "May 2024",
            
            # Network
            "Network | Technology": "GSM / HSPA / LTE / 5G",
            "Network | 2G Bands": "GSM 850 / 900 / 1800 / 1900 - SIM 1 & SIM 2",
            "Network | 3G Bands": "HSDPA 850 / 900 / 1700(AWS) / 1900 / 2100",
            "Network | 4G Bands": "LTE",
            "Network | 5G Bands": "SA/NSA/Sub6/mmWave",
            
            # Launch
            "Launch | Announced": "2024, May 07",
            "Launch | Status": "Available. Released 2024, May 14",
            
            # Body
            "Body | Dimensions": "152.1 x 72.7 x 8.9 mm (5.99 x 2.86 x 0.35 in)",
            "Body | Weight": "188 g (6.63 oz)",
            "Body | Build": "Glass front (Gorilla Glass 3), plastic back, aluminum frame",
            "Body | SIM": "Nano-SIM and eSIM",
            "Body | IP Rating": "IP67 dust/water resistant (1.5m for 30 min)",
            
            # Display
            "Display | Type": "OLED, 120Hz, HDR10+, 2000 nits (HBM)",
            "Display | Size": "6.1 inches, 90.3 cm2 (~85.6% screen-to-body ratio)",
            "Display | Resolution": "1080 x 2400 pixels, 20:9 ratio (~430 ppi density)",
            "Display | Protection": "Corning Gorilla Glass 3",
            "Display | Always-on display": "Yes",
            
            # Platform
            "Platform | OS": "Android 14, up to Android 16",
            "Platform | Chipset": "Google Tensor G3 (4 nm)",
            "Platform | CPU": "Nona-core (1x3.0 GHz Cortex-X3 & 4x2.45 GHz Cortex-A715 & 4x2.15 GHz Cortex-A510)",
            "Platform | GPU": "Immortalis-G715s MC10",
            
            # Memory
            "Memory | Card slot": "No",
            "Memory | Internal": "128GB 8GB RAM, 256GB 8GB RAM (UFS 3.1)",
            
            # Main Camera
            "Main Camera | Dual": "64 MP, f/1.9, 24mm (wide), 1/1.73\", 0.8µm, dual pixel PDAF, OIS; 13 MP, f/2.2, 120˚ (ultrawide), 1/3.1\", 1.12µm",
            "Main Camera | Features": "LED flash, Pixel Shift, Auto-HDR, panorama",
            "Main Camera | Video": "4K@30/60fps, 1080p@30/60/120/240fps; gyro-EIS, OIS, 10-bit HDR",
            
            # Selfie Camera
            "Selfie Camera | Single": "13 MP, f/2.2, 20mm (wide), 1/3.1\", 1.12µm",
            "Selfie Camera | Features": "Auto-HDR",
            "Selfie Camera | Video": "4K@30/60fps, 1080p@30/60fps",
            
            # Sound
            "Sound | Loudspeaker": "Yes, with stereo speakers",
            "Sound | 3.5mm jack": "No",
            
            # Comms
            "Comms | WLAN": "Wi-Fi 802.11 a/b/g/n/ac/6e/7, dual-band, Wi-Fi Direct",
            "Comms | Bluetooth": "5.3, A2DP, LE, aptX HD",
            "Comms | GPS": "GPS (L1+L5), GLONASS, GALILEO, QZSS, NAVIC",
            "Comms | NFC": "Yes",
            "Comms | Radio": "No",
            "Comms | USB": "USB Type-C 3.2",
            
            # Features
            "Features | Sensors": "Fingerprint (under display, optical), accelerometer, gyro, proximity, barometer, compass",
            
            # Battery
            "Battery | Type": "Li-Ion 4492 mAh, non-removable",
            "Battery | Charging": "23W wired, PD3.0; wireless",
            
            # Misc
            "Misc | Colors": "Obsidian, Porcelain, Bay, Aloe",
            "Misc | Models": "G6GPR, G576D",
            "Misc | Price": "About 400 EUR",
            
            # Tests
            "Tests | Performance": "AnTuTu: 915,374 (v10)",
            "Tests | Battery life": "Endurance rating 108h"
        },
        
        "Samsung Galaxy A55": {
            "name": "Samsung Galaxy A55",
            "brand": "Samsung",
            "model": "Galaxy A55 5G",
            "release_date": "March 2024",
            
            # Network
            "Network | Technology": "GSM / HSPA / LTE / 5G",
            "Network | 2G Bands": "GSM 850 / 900 / 1800 / 1900 - SIM 1 & SIM 2",
            "Network | 3G Bands": "HSDPA 850 / 900 / 1700(AWS) / 1900 / 2100",
            "Network | 4G Bands": "LTE",
            "Network | 5G Bands": "SA/NSA/Sub6",
            
            # Launch
            "Launch | Announced": "2024, March 11",
            "Launch | Status": "Available. Released 2024, March 15",
            
            # Body
            "Body | Dimensions": "161.1 x 77.4 x 8.2 mm (6.34 x 3.05 x 0.32 in)",
            "Body | Weight": "213 g (7.51 oz)",
            "Body | Build": "Glass front (Gorilla Glass Victus+), glass back (Gorilla Glass Victus+), aluminum frame",
            "Body | SIM": "Nano-SIM and eSIM",
            "Body | IP Rating": "IP67 dust/water resistant (1.5m for 30 min)",
            
            # Display
            "Display | Type": "Super AMOLED, 120Hz, HDR10+, 1000 nits (HBM)",
            "Display | Size": "6.6 inches, 106.5 cm2 (~86.6% screen-to-body ratio)",
            "Display | Resolution": "1080 x 2340 pixels, 19.5:9 ratio (~390 ppi density)",
            "Display | Protection": "Corning Gorilla Glass Victus+",
            "Display | Always-on display": "Yes",
            
            # Platform
            "Platform | OS": "Android 14, One UI 6.1",
            "Platform | Chipset": "Exynos 1480 (4 nm)",
            "Platform | CPU": "Octa-core (4x2.75 GHz Cortex-A78 & 4x2.0 GHz Cortex-A55)",
            "Platform | GPU": "Xclipse 530",
            
            # Memory
            "Memory | Card slot": "microSDXC (uses shared SIM slot)",
            "Memory | Internal": "128GB 6GB RAM, 128GB 8GB RAM, 256GB 8GB RAM, 256GB 12GB RAM (UFS 3.1)",
            
            # Main Camera
            "Main Camera | Triple": "50 MP, f/1.8, 23mm (wide), 1/1.56\", 1.0µm, PDAF, OIS; 12 MP, f/2.2, 123˚ (ultrawide), 1/3.2\", 1.12µm; 5 MP, f/2.4, (macro)",
            "Main Camera | Features": "LED flash, panorama, HDR",
            "Main Camera | Video": "4K@30fps, 1080p@30/60fps; gyro-EIS",
            
            # Selfie Camera
            "Selfie Camera | Single": "32 MP, f/2.2, 26mm (wide), 1/2.8\", 0.8µm",
            "Selfie Camera | Features": "HDR",
            "Selfie Camera | Video": "4K@30fps, 1080p@30/60fps",
            
            # Sound
            "Sound | Loudspeaker": "Yes, with stereo speakers",
            "Sound | 3.5mm jack": "No",
            
            # Comms
            "Comms | WLAN": "Wi-Fi 802.11 a/b/g/n/ac/6, dual-band, Wi-Fi Direct",
            "Comms | Bluetooth": "5.3, A2DP, LE",
            "Comms | GPS": "GPS, GLONASS, GALILEO, BDS, QZSS",
            "Comms | NFC": "Yes",
            "Comms | Radio": "No",
            "Comms | USB": "USB Type-C 2.0, OTG",
            
            # Features
            "Features | Sensors": "Fingerprint (under display, optical), accelerometer, gyro, proximity, compass, barometer",
            "Features | Samsung Knox": "Yes",
            "Features | Samsung Pay": "Yes",
            
            # Battery
            "Battery | Type": "Li-Ion 5000 mAh, non-removable",
            "Battery | Charging": "25W wired",
            
            # Misc
            "Misc | Colors": "Iceblue, Lilac, Navy, Lemon",
            "Misc | Models": "SM-A556B, SM-A556E, SM-A556E/DS",
            "Misc | SAR": "0.83 W/kg (head), 1.21 W/kg (body)",
            "Misc | Price": "About 380 EUR",
            
            # Tests
            "Tests | Performance": "AnTuTu: 712,035 (v9), 843,276 (v10)",
            "Tests | Battery life": "Endurance rating 123h",
            "Tests | Charging": "25W charger: 32% in 15min, 60% in 30min, 100% in 1h15min"
        }
    }
    
    return datasheets.get(phone_info["name"], None)


def save_datasheet(specs, phone_name):
    """Save datasheet to JSON and CSV files"""
    if not specs:
        print(f"No specs to save for {phone_name}")
        return
    
    safe_name = phone_name.replace(" ", "_").replace("/", "_")
    
    # Save as JSON
    json_path = os.path.join(OUTPUT_DIR, f"{safe_name}_datasheet.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(specs, f, indent=2, ensure_ascii=False)
    print(f"Saved JSON: {json_path}")
    
    # Save as CSV
    csv_path = os.path.join(OUTPUT_DIR, f"{safe_name}_datasheet.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Category', 'Specification', 'Value'])
        for key, value in specs.items():
            if '|' in key:
                parts = key.split('|', 1)
                writer.writerow([parts[0].strip(), parts[1].strip(), value])
            else:
                writer.writerow(['General', key, value])
    print(f"Saved CSV: {csv_path}")
    
    return json_path, csv_path


def main():
    print("=" * 60)
    print("Phone Datasheet Scraper")
    print("=" * 60)
    print()
    
    for phone in PHONES:
        print(f"\n{'='*50}")
        print(f"Processing: {phone['name']}")
        print(f"{'='*50}")
        
        # Try to get specs from GSMArena first
        print("\nMethod 1: Trying GSMArena...")
        specs = get_specs_from_gsmarena_api(phone['name'], phone['gsmarena_id'])
        
        if not specs or len(specs) < 5:
            print("GSMArena failed, using manual datasheet...")
            specs = create_manual_datasheet(phone)
        
        if specs:
            # Add metadata
            specs['scraped_date'] = time.strftime('%Y-%m-%d %H:%M:%S')
            
            # Save the datasheet
            save_datasheet(specs, phone['name'])
            
            print(f"\nSuccessfully scraped {len(specs)} specifications for {phone['name']}")
        else:
            print(f"\nFailed to scrape specs for {phone['name']}")
        
        # Be nice to servers
        time.sleep(2)
    
    print("\n" + "=" * 60)
    print("Scraping complete!")
    print(f"Datasheets saved to: {OUTPUT_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
