import os

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from app01.models import Admin
from app01.utils.encrypt import md5


class Command(BaseCommand):
    help = 'Replace the initial administrator password before serving production traffic.'

    def handle(self, *args, **options):
        if settings.DEBUG:
            return

        default_admin = Admin.objects.filter(username='Admin', password=md5('123'))
        if not default_admin.exists():
            return

        password = os.getenv('DJANGO_INITIAL_ADMIN_PASSWORD', '').strip()
        if len(password) < 16:
            raise CommandError('Set DJANGO_INITIAL_ADMIN_PASSWORD to a unique password of at least 16 characters.')

        default_admin.update(password=md5(password))
