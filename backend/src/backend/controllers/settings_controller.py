"""Application settings: load, update, back up and restore, plus system and resource info."""

import asyncio
import json
import logging
import os
from datetime import UTC, datetime
from typing import Any, cast

from pydantic import ValidationError

from backend.core.pipeline.engine.connections import manager
from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator
from backend.core.platform import runtime_settings
from backend.core.platform.config import settings
from backend.core.platform.logging_config import mask_url_credentials
from backend.core.platform.settings_catalog import storage_locations

logger = logging.getLogger(__name__)


STORAGE_LOCATIONS_KEY = "storage_locations"
LEGACY_STORAGE_KEYS = ("data_path", "model_path", "temp_path")


class InvalidBackupError(ValueError):
    """A backup carries runtime settings outside their limits."""


class SettingsController:
    """Controller for application settings management"""

    def __init__(self, orchestrator: PipelineOrchestrator) -> None:
        self.orchestrator = orchestrator
        self.settings_file = settings.USER_CONFIG_PATH / "settings.json"
        self.backup_dir = settings.BACKUP_DIR
        self._ensure_directories()
        self._load_settings()

    def _ensure_directories(self) -> None:
        """Ensure required directories exist"""
        self.settings_file.parent.mkdir(parents=True, exist_ok=True)
        self.backup_dir.mkdir(parents=True, exist_ok=True)

    def _load_settings(self) -> None:
        """Load settings from file"""
        try:
            if self.settings_file.exists():
                with open(self.settings_file) as f:
                    self.settings = json.load(f)
                for key in LEGACY_STORAGE_KEYS:  # saved by older versions; they decide nothing (ISS-0012)
                    (self.settings.get("storage") or {}).pop(key, None)
                self.settings.pop(STORAGE_LOCATIONS_KEY, None)
            else:
                self.settings = self._get_default_settings()
                self._save_settings()
        except Exception as e:
            logger.error(f"Failed to load settings: {e}")
            self.settings = self._get_default_settings()
            raise e

    def _save_settings(self) -> None:
        """Save settings to file"""
        try:
            with open(self.settings_file, 'w') as f:
                json.dump(self.settings, f, indent=2, default=str)
            logger.info("Settings saved successfully")
        except Exception as e:
            logger.error(f"Failed to save settings: {e}")
            raise

    def _get_default_settings(self) -> dict[str, Any]:
        """Get default settings configuration"""
        with open(settings.DEFAULT_SETTINGS_FILE_PATH) as f:
            return cast(dict[str, Any], json.load(f))

    async def get_settings(self) -> dict[str, Any]:
        """All settings, plus the storage locations in use (read-only: they come from backend/.env, ISS-0012)."""
        return {**self.settings, STORAGE_LOCATIONS_KEY: storage_locations()}

    async def update_runtime_settings(self, update: runtime_settings.RuntimeSettingsUpdate) -> dict[str, tuple[Any, Any]]:
        """Save and apply editable settings (Settings screen); returns the changes as (before, after)."""
        changes = await asyncio.to_thread(runtime_settings.save, settings, update)
        if "PIPELINE_WORKERS" in changes:
            await self.orchestrator.resize_worker_pool(settings.PIPELINE_WORKERS)
        return changes

    async def _replace_runtime(self, values: dict[str, Any]) -> None:
        """Make ``values`` the runtime overrides (what a restore or a reset sets); ValueError names a bad value."""
        base = type(settings)()  # backend/.env and the defaults, without the saved overrides
        try:
            changes = await asyncio.to_thread(runtime_settings.replace_overrides, settings, values, base.model_dump())
        except ValidationError as exc:
            raise InvalidBackupError(f"The saved runtime settings are not valid: {exc.errors()[0]['msg']}") from exc
        if "PIPELINE_WORKERS" in changes:
            await self.orchestrator.resize_worker_pool(settings.PIPELINE_WORKERS)

    async def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Update settings"""
        try:
            # Deep merge updates. Storage locations are read-only here; legacy path keys decide nothing (ISS-0012).
            updates = {k: v for k, v in updates.items() if k != STORAGE_LOCATIONS_KEY}
            for key in LEGACY_STORAGE_KEYS:
                (updates.get("storage") or {}).pop(key, None)
            self._deep_update(self.settings, updates)
            self._save_settings()
            
            # Notify about settings change
            await manager.broadcast_to_all_clients({
                "type": "settings_updated",
                "data": {"timestamp": datetime.now(UTC).isoformat()}
            })
            
            logger.info("Settings updated successfully")
            return {"message": "Settings updated successfully", "settings": self.settings}
        except Exception as e:
            logger.error(f"Failed to update settings: {e}")
            raise

    def _deep_update(self, base: dict[str, Any], updates: dict[str, Any]) -> None:
        """Deep update dictionary"""
        for key, value in updates.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_update(base[key], value)
            else:
                base[key] = value

    async def reset_settings(self) -> dict[str, Any]:
        """Reset settings to defaults"""
        try:
            self.settings = self._get_default_settings()
            self._save_settings()
            await self._replace_runtime({})  # editable runtime values go back to backend/.env (ISS-0273)
            
            logger.info("Settings reset to defaults")
            return {"message": "Settings reset to defaults", "settings": self.settings}
        except Exception as e:
            logger.error(f"Failed to reset settings: {e}")
            raise

    async def export_settings(self) -> dict[str, Any]:
        """Export settings as JSON"""
        try:
            export_data = {
                "settings": self.settings,
                "runtime_overrides": runtime_settings.current_overrides(settings),
                "exported_at": datetime.now(UTC).isoformat(),
                "version": "1.0"
            }
            return export_data
        except Exception as e:
            logger.error(f"Failed to export settings: {e}")
            raise

    async def import_settings(self, import_data: dict[str, Any]) -> dict[str, Any]:
        """Import settings from JSON"""
        try:
            if "settings" in import_data:
                self.settings = import_data["settings"]
            else:
                self.settings = import_data
            
            self._save_settings()
            
            logger.info("Settings imported successfully")
            return {"message": "Settings imported successfully", "settings": self.settings}
        except Exception as e:
            logger.error(f"Failed to import settings: {e}")
            raise

    async def create_backup(self) -> dict[str, Any]:
        """Create a backup of current settings"""
        try:
            backup_id = f"backup_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
            backup_file = self.backup_dir / f"{backup_id}.json"
            
            backup_data = {
                "backup_id": backup_id,
                "created_at": datetime.now(UTC).isoformat(),
                "settings": self.settings,
                "runtime_overrides": runtime_settings.current_overrides(settings),
                "version": "1.0"
            }
            
            with open(backup_file, 'w') as f:
                json.dump(backup_data, f, indent=2, default=str)
            
            # Clean old backups
            await self._clean_old_backups()
            
            logger.info(f"Backup created: {backup_id}")
            return {"message": "Backup created successfully", "backup_id": backup_id}
        except Exception as e:
            logger.error(f"Failed to create backup: {e}")
            raise

    async def _clean_old_backups(self) -> None:
        """Clean old backups"""
        try:
            backups = sorted(self.backup_dir.glob("backup_*.json"))
            max_backups = self.settings.get("storage", {}).get("max_backups", 10)
            
            if len(backups) > max_backups:
                for backup in backups[:-max_backups]:
                    backup.unlink()
                    logger.info(f"Removed old backup: {backup.name}")
        except Exception as e:
            logger.error(f"Failed to clean old backups: {e}", exc_info=True)

    async def list_backups(self) -> dict[str, Any]:
        """List all available backups"""
        try:
            backups = []
            for backup_file in sorted(self.backup_dir.glob("backup_*.json"), reverse=True):
                try:
                    with open(backup_file) as f:
                        data = json.load(f)
                        backups.append({
                            "backup_id": data.get("backup_id", backup_file.stem),
                            "created_at": data.get("created_at"),
                            "file_name": backup_file.name,
                            "size_bytes": backup_file.stat().st_size
                        })
                except Exception as e:
                    logger.error(f"Failed to read backup {backup_file}: {e}", exc_info=True)
                    continue
            
            return {"backups": backups, "total": len(backups)}
        except Exception as e:
            logger.error(f"Failed to list backups: {e}")
            raise

    async def restore_backup(self, backup_id: str) -> dict[str, Any]:
        """Restore settings from backup"""
        try:
            backup_file = self.backup_dir / f"{backup_id}.json"
            if not backup_file.exists():
                # Try with .json extension if not provided
                if not backup_id.endswith('.json'):
                    backup_file = self.backup_dir / f"{backup_id}.json"
                if not backup_file.exists():
                    raise ValueError(f"Backup {backup_id} not found")
            
            with open(backup_file) as f:
                backup_data = json.load(f)
            
            if "settings" in backup_data:
                self.settings = backup_data["settings"]
            else:
                self.settings = backup_data
            
            self._save_settings()
            if "runtime_overrides" in backup_data:  # backups made before ISS-0273 carry none: leave the overrides alone
                await self._replace_runtime(backup_data["runtime_overrides"])
            
            logger.info(f"Restored backup: {backup_id}")
            return {"message": "Backup restored successfully", "settings": self.settings}
        except Exception as e:
            logger.error(f"Failed to restore backup: {e}")
            raise

    async def delete_backup(self, backup_id: str) -> dict[str, Any]:
        """Delete a backup"""
        try:
            backup_file = self.backup_dir / f"{backup_id}.json"
            if not backup_file.exists():
                if not backup_id.endswith('.json'):
                    backup_file = self.backup_dir / f"{backup_id}.json"
                if not backup_file.exists():
                    raise ValueError(f"Backup {backup_id} not found")
            
            backup_file.unlink()
            
            logger.info(f"Deleted backup: {backup_id}")
            return {"message": f"Backup {backup_id} deleted successfully"}
        except Exception as e:
            logger.error(f"Failed to delete backup: {e}")
            raise

    async def get_environment_variables(self) -> dict[str, Any]:
        """Get environment variables (masked)"""
        try:
            # Get relevant environment variables
            env_vars = {}
            sensitive_keys = ['KEY', 'SECRET', 'PASSWORD', 'TOKEN', 'API_KEY']
            
            for key, value in os.environ.items():
                # Filter to show only relevant app variables
                if key.startswith(('APP_', 'ML_', 'MODEL_', 'DATA_', 'API_', 'DB_', 'REDIS_')):
                    # Mask sensitive values
                    if any(sensitive in key.upper() for sensitive in sensitive_keys):
                        env_vars[key] = '***MASKED***'
                    else:
                        env_vars[key] = mask_url_credentials(value)
            
            return {"environment_variables": env_vars, "count": len(env_vars)}
        except Exception as e:
            logger.error(f"Failed to get environment variables: {e}")
            raise

    async def get_system_info(self) -> dict[str, Any]:
        """Get system information"""
        import platform

        import psutil
        
        try:
            system_info = {
                "platform": platform.platform(),
                "python_version": platform.python_version(),
                "hostname": platform.node(),
                "cpu_count": psutil.cpu_count(),
                "cpu_percent": psutil.cpu_percent(interval=1),
                "memory": {
                    "total_gb": psutil.virtual_memory().total / (1024**3),
                    "available_gb": psutil.virtual_memory().available / (1024**3),
                    "percent": psutil.virtual_memory().percent
                },
                "disk": {
                    "total_gb": psutil.disk_usage('/').total / (1024**3),
                    "used_gb": psutil.disk_usage('/').used / (1024**3),
                    "free_gb": psutil.disk_usage('/').free / (1024**3),
                    "percent": psutil.disk_usage('/').percent
                },
                "app_version": self.settings.get("general", {}).get("version", "1.0.0"),
                "uptime_seconds": self._get_uptime()
            }
            
            return system_info
        except Exception as e:
            logger.error(f"Failed to get system info: {e}")
            raise

    def _get_uptime(self) -> float:
        """Get system uptime"""
        try:
            with open('/proc/uptime') as f:
                uptime_seconds = float(f.readline().split()[0])
                return uptime_seconds
        except (OSError, ValueError, IndexError):
            return 0

    async def get_resource_usage(self) -> dict[str, Any]:
        """Get current resource usage"""
        import psutil
        
        try:
            resource_usage = {
                "cpu": {
                    "percent": psutil.cpu_percent(interval=1),
                    "per_cpu": psutil.cpu_percent(interval=1, percpu=True)
                },
                "memory": {
                    "percent": psutil.virtual_memory().percent,
                    "used_gb": psutil.virtual_memory().used / (1024**3),
                    "available_gb": psutil.virtual_memory().available / (1024**3)
                },
                "disk": {
                    "percent": psutil.disk_usage('/').percent,
                    "used_gb": psutil.disk_usage('/').used / (1024**3),
                    "free_gb": psutil.disk_usage('/').free / (1024**3)
                },
                "active_jobs": len(self.orchestrator.get_active_jobs()) if hasattr(self.orchestrator, 'active_jobs') else 0,
                "queued_jobs": await self.orchestrator.queued_job_count(),
            }
            
            return resource_usage
        except Exception as e:
            logger.error(f"Failed to get resource usage: {e}")
            raise